"""The pre-selection strategy and top-k planner on the driven runtime."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_direct_runtime import EmptyPlan, FixedRows, ReversedDelivery
from test_driver import ScriptedEvaluator
from test_genome_ga_pso_runtime import _swarm
from test_individual_based_runtime import (
    _SURROGATE,
    _TRUE,
    _X,
    _drive,
    _EmptyGA,
    _encoder_diagnostics,
    _FaultyGlobalManager,
    _FaultyRBF,
    _fixed,
    _ga,
    _genome_algorithm,
    _ib,
    _ids,
    _manager,
    _max_problem,
    _missing_encoder_problem,
    _PartialEvaluator,
    _permutation_problem,
    _preparation_errors,
    _problem,
    _RecordingFeedback,
    _runtime,
    _same,
    _ScaleEncoder,
    _sequence_problem,
    _short_pso,
    _sources,
)
from test_steady_state_runtime import (
    _ContractPlanner,
    _HeldEvaluator,
    _MeanCrossover,
    _RecordingGA,
    _ShiftMutation,
    _UnknownCandidateFeedback,
)
from test_surrogate_manager_runtime import RecordingComparison

from saealib import (
    GA,
    PSO,
    CrossoverBLXAlpha,
    MutationUniform,
    PreSelectionStrategy,
    RandomInitializer,
    SequentialSelection,
    SerialEvaluator,
    Termination,
    TopKEvaluation,
    TruncationSelection,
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
from saealib.algorithms.pso import _PSOComponent
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import (
    Progress,
    ProposalResults,
    StepStatus,
)
from saealib.execution.initializer import GenomeInitializer
from saealib.execution.initializer import (
    RandomInitializer as DrivenRandom,
)
from saealib.execution.ledger import EvaluationPlan as LedgerEvaluationPlan
from saealib.execution.ledger import PlannedEvaluation
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.policies.evaluation import (
    EvaluateAll,
    _StrategyTopKPlanner,
    _TopKEvaluationComponent,
)
from saealib.policies.feedback import (
    MixedFeedback,
    NoFeedback,
    TrueOnlyFeedback,
)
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
from saealib.surrogate.manager import product_combine
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.rbf_kernels import GaussianKernel


class _ScoreAcquisition(AcquisitionFunction):
    direction_sensitive = False

    def __init__(self, scores: list[float]) -> None:
        self.scores = np.asarray(scores, dtype=np.float64)

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
        progress=None,
    ) -> AcquisitionResult:
        del candidates_x, prediction, archive, rng, prepared, progress
        return AcquisitionResult(scores=self.scores.copy())


class _RecordingCORS(CORSDistance):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.prepared: list[tuple[int, float]] = []

    def prepare(self, archive, rng=None, *, progress):
        reference = super().prepare(archive, rng=rng, progress=progress)
        self.prepared.append((progress.decision_count, reference.beta))
        return reference


class _RecordingSwarm(_PSOComponent):
    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.tells = 0

    def tell(self, population, offspring, feedback, *, comparator):
        super().tell(population, offspring, feedback, comparator=comparator)
        self.tells += 1


def _recording_swarm(problem) -> _RecordingSwarm:
    return _swarm(problem, cls=_RecordingSwarm)


def _ps(
    problem,
    *,
    algorithm=None,
    manager=None,
    acquisition=None,
    n_candidates: Any = 10,
    n_select: Any = 3,
    **options: Any,
):
    return PreSelectionStrategy(n_candidates, n_select)._for_driver(
        algorithm=_ga(problem) if algorithm is None else algorithm,
        surrogate_manager=_manager() if manager is None else manager,
        acquisition=MeanPrediction() if acquisition is None else acquisition,
        **options,
    )


def test_topk_component_validates_selects_stable_ties_and_empty_plans() -> None:
    problem = _problem()
    with _runtime(problem, _ps(problem), termination=max_gen(0)) as run:
        assert run.step() is StepStatus.ADVANCED
        candidates = run.optimization.observation.archive.extract(np.arange(5))
    for bad in (-1, True, np.bool_(True), 1.5, "3", None):
        with pytest.raises(ValidationError):
            _TopKEvaluationComponent(bad)
        with pytest.raises(ValidationError):
            TopKEvaluation(bad)._for_driver()
    normalized = TopKEvaluation(np.int64(2))._for_driver()
    assert normalized.k == 2 and type(normalized.k) is int
    assert TopKEvaluation(0)._for_driver().k == 0
    planner = TopKEvaluation(2, sanitize_nonfinite=True)._for_driver()
    assert planner.sanitize_nonfinite is True
    scores = AcquisitionResult(
        scores=np.array([1.0, np.nan, 3.0, 2.0, 0.5], dtype=np.float64)
    )
    assert planner.plan(candidates, scores).requests[0].candidate_ids.tolist() == [
        _ids(candidates)[2],
        _ids(candidates)[3],
    ]
    assert planner.plan(candidates, scores, k=3).requests[0].candidate_ids.tolist() == [
        _ids(candidates)[2],
        _ids(candidates)[3],
        _ids(candidates)[0],
    ]
    with pytest.raises(ValidationError, match="non-negative"):
        planner.plan(candidates, scores, k=-1)
    assert planner.plan(candidates, scores, limit=1).requests[
        0
    ].candidate_ids.tolist() == [_ids(candidates)[2]]
    tied = AcquisitionResult(
        scores=np.array([1.0, 5.0, 5.0, 5.0, 2.0], dtype=np.float64)
    )
    assert planner.plan(candidates, tied).requests[0].candidate_ids.tolist() == [
        _ids(candidates)[1],
        _ids(candidates)[2],
    ]
    assert TopKEvaluation(0)._for_driver().plan(candidates, tied).requests == ()
    with pytest.raises(ValidationError):
        _TopKEvaluationComponent(2, sanitize_nonfinite=False).plan(candidates, scores)
    with pytest.raises(ValidationError, match="within the score vector"):
        TopKEvaluation(6)._for_driver().plan(candidates, tied)
    empty = candidates.empty_like(capacity=0)
    assert planner.plan(empty, None).requests == ()
    assert _StrategyTopKPlanner(2).plan(empty, None).requests == ()


def test_pre_selection_assembly_roles_fresh_defaults_and_subclass_refusal() -> None:
    problem = _problem()

    def build(*, n_candidates=10, n_select=3, planner=None):
        return PreSelectionStrategy(n_candidates, n_select)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
            evaluation_planner=planner,
        )

    with pytest.raises(ConfigurationError, match="PreSelectionStrategy"):
        PreSelectionStrategy(10, 3)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            acquisition=MeanPrediction(),
        )
    with pytest.raises(ConfigurationError, match="evaluation_planner"):
        build(planner=TopKEvaluation(2))
    with pytest.raises(ConfigurationError, match="evaluation_planner"):
        build(planner=EvaluateAll())
    with pytest.raises(ConfigurationError, match="algorithm"):
        PreSelectionStrategy(10, 3)._for_driver(
            algorithm=GA(
                CrossoverBLXAlpha(prob=1.0, alpha=0.4),
                MutationUniform(prob_var=0.5),
                SequentialSelection(),
                TruncationSelection(),
            ),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
        )
    with pytest.raises(ConfigurationError, match="acquisition"):
        PreSelectionStrategy(10, 3)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=_manager(),
            acquisition=object(),
        )
    with pytest.raises(ConfigurationError, match="feedback"):
        PreSelectionStrategy(10, 3)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
            feedback_builder=object(),
        )
    for bad in (0, -1, True, np.bool_(True), 1.5, "3", None, np.nan, np.inf):
        with pytest.raises(ValidationError):
            build(n_candidates=bad)
        with pytest.raises(ValidationError):
            build(n_select=bad)
        with pytest.raises(ValidationError):
            build(n_candidates=bad, planner=TopKEvaluation(2)._for_driver())
        with pytest.raises(ValidationError):
            build(n_select=bad, planner=TopKEvaluation(2)._for_driver())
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
    planner, builder = EvaluateAll()._for_driver(), _RecordingFeedback()
    kept = build(planner=planner)
    assert kept.evaluation_planner is planner
    kept_feedback = PreSelectionStrategy(10, 3)._for_driver(
        algorithm=_ga(problem),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
        feedback_builder=builder,
    )
    assert kept_feedback.feedback_builder is builder

    class DerivedStrategy(PreSelectionStrategy):
        pass

    class DerivedPlanner(TopKEvaluation):
        pass

    with pytest.raises(ConfigurationError, match="_for_driver"):
        DerivedStrategy(10, 3)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
        )
    with pytest.raises(ConfigurationError, match="_for_driver"):
        DerivedPlanner(2)._for_driver()


def test_builtin_ga_rbf_run_completes_with_counts_and_generation_end() -> None:
    problem = _problem()
    manager = _manager(recording=True)
    strategy = _ps(problem, manager=manager)
    with _runtime(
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
            assert all(source == _TRUE for source in _sources(collection))
    diagnostic = _encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.INFO,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    assert "framework default" in diagnostic[0].message
    assert manager.ends == [(1, 11), (2, 14), (3, 17)]


def test_cors_local_composite_and_pairwise_managers_complete() -> None:
    problem = _problem()
    acquisition = _RecordingCORS(delta=1.0, search_pattern=(0.9, 0.4, 0.0))
    strategy = _ps(problem, n_candidates=8, n_select=1, acquisition=acquisition)
    with _runtime(problem, strategy, termination=max_gen(4), seed=7) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (4, 12, 4)
        assert all(source == _TRUE for source in _sources(obs.archive))
    assert acquisition.prepared == [(0, 0.9), (1, 0.4), (2, 0.0), (3, 0.9)]
    local = LocalSurrogateManager(
        RBFSurrogate(GaussianKernel()), KNNObjectiveSet(3)
    )._for_driver()
    with _runtime(
        problem,
        _ps(problem, manager=local),
        termination=max_gen(2),
        seed=7,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert run.ledger.charged == 14
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )
    constrained = _problem(constrained=True)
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
    )._for_driver()
    combined = CompositeAcquisition(
        {
            "objective": MeanPrediction(),
            "constraint": ProductOfFeasibility(),
            "feasibility": MeanPrediction(direction=np.array([1.0])),
        },
        combine_fn=product_combine,
    )
    with _runtime(
        constrained,
        _ps(constrained, manager=composite, acquisition=combined),
        termination=max_gen(2),
        seed=7,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        for collection in (obs.population, obs.archive, obs.pareto_archive):
            assert all(source == _TRUE for source in _sources(collection))
            for row in range(len(collection)):
                expected = float(np.sum(collection.get_array("x")[row]))
                assert collection.get_array("g")[row, 0] == pytest.approx(expected)
                assert collection.get_array("cv")[row] == pytest.approx(
                    max(0.0, expected)
                )
    pairwise = PairwiseSurrogateManager(RecordingComparison())._for_driver()
    with _runtime(
        problem,
        _ps(
            problem,
            n_candidates=8,
            n_select=2,
            manager=pairwise,
            acquisition=WinRateAcquisition(),
        ),
        termination=max_gen(1),
        seed=7,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert run.ledger.charged == 10
        obs = run.optimization.observation
        for collection in (obs.population, obs.archive, obs.pareto_archive):
            assert all(source == _TRUE for source in _sources(collection))
        assert np.isfinite(obs.population.get_array("f")).all()


def test_pso_tell_rules_and_candidate_pool_cap() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    manager = _manager(recording=True)
    swarm = _recording_swarm(problem)
    with _runtime(
        problem,
        _ps(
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
        before = _ids(run.optimization.observation.population)
        assert run.step() is StepStatus.ADVANCED
        assert swarm.tells == 0
        assert _ids(run.optimization.observation.population) == before
        assert len(evaluator.submitted[1].candidate_ids) == 2
        assert set(_sources(run.optimization.observation.population)) == {_TRUE}
        assert len(run.optimization.observation.archive) == 10
        assert manager.ends == [(1, 10)]
    swarm = _recording_swarm(problem)
    with _runtime(
        problem,
        _ps(
            problem,
            algorithm=swarm,
            n_candidates=10,
            n_select=2,
            feedback_builder=MixedFeedback(),
        ),
        termination=max_gen(1),
        seed=23,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert swarm.tells == 1
        pop = run.optimization.observation.population
        assert len(pop) == 5 and set(_sources(pop)) == {_TRUE, _SURROGATE}
    for n_candidates, n_select in ((20, 8), (3, 5)):
        evaluator = ScriptedEvaluator()
        swarm = _recording_swarm(problem)
        with _runtime(
            problem,
            _ps(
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
            before = _ids(run.optimization.observation.population)
            assert run.step() is StepStatus.ADVANCED
            assert run.ledger.charged == 13
            assert len(evaluator.submitted[1].candidate_ids) == 5
            assert swarm.tells == 1
            pop = run.optimization.observation.population
            assert set(_sources(pop)) == {_TRUE}
            assert len(pop) == 5
            assert _ids(pop) != before
            assert all(
                source == _TRUE
                for source in _sources(run.optimization.observation.archive)
            )


def test_public_and_driven_pre_selection_match_on_fixed_inputs(monkeypatch) -> None:
    problem = _problem()
    evaluator_public = ScriptedEvaluator()
    _fixed(monkeypatch)
    public = (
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
        .set_strategy(PreSelectionStrategy(10, 3))
        .set_surrogate_manager(GlobalSurrogateManager(RBFSurrogate(GaussianKernel())))
        .set_acquisition(MeanPrediction())
        .set_evaluator(evaluator_public)
        .set_termination(Termination(max_gen(2)))
    )
    public_state = public.run()
    evaluator_driven = ScriptedEvaluator()
    strategy = _ps(
        problem,
        algorithm=_ga(problem, deterministic=True),
        n_candidates=10,
        n_select=3,
    )
    initializer = FixedRows(_X.tolist())
    initializer.n_init_population = 5
    with _runtime(
        problem,
        strategy,
        evaluator_driven,
        initializer=initializer,
        termination=max_gen(2),
        seed=11,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert [r.candidate_ids.tolist() for r in evaluator_public.submitted] == [
            r.candidate_ids.tolist() for r in evaluator_driven.submitted[1:]
        ]
        assert (obs.gen, obs.fe, obs.decision_count) == (
            public_state.gen,
            public_state.fe,
            public_state.decision_count,
        )
        _same(
            obs.population,
            public_state.population,
            ("x", "f", "g", "cv", "objective_source"),
        )
        for name in ("archive", "pareto_archive"):
            _same(
                getattr(obs, name),
                getattr(public_state, name),
                ("x", "f", "g", "cv", "objective_source"),
            )


def test_topk_selection_cap_zero_plan_and_nonfinite_scores() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    tied = _ps(
        problem,
        n_candidates=6,
        n_select=3,
        acquisition=_ScoreAcquisition([1.0, 5.0, 5.0, 5.0, 2.0, 5.0]),
    )
    with _runtime(problem, tied, evaluator, termination=max_gen(1), seed=11) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert evaluator.submitted[1].candidate_ids.tolist() == [9, 10, 11]
    evaluator = ScriptedEvaluator()
    capped = _ps(problem, n_candidates=6, n_select=16)
    with _runtime(problem, capped, evaluator, termination=max_gen(1), seed=11) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert len(evaluator.submitted[1].candidate_ids) == 6
        assert run.ledger.charged == 14
    evaluator = ScriptedEvaluator()
    nan_scores = [np.nan, 2.0, -np.inf, 5.0, np.inf, 1.0]
    sanitized = _ps(
        problem,
        n_candidates=6,
        n_select=2,
        acquisition=_ScoreAcquisition(nan_scores),
    )
    with _runtime(
        problem, sanitized, evaluator, termination=max_gen(1), seed=11
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert evaluator.submitted[1].candidate_ids.tolist() == [11, 9]
    strict = _ps(
        problem,
        n_candidates=6,
        n_select=2,
        acquisition=_ScoreAcquisition(nan_scores),
        evaluation_planner=TopKEvaluation(2, sanitize_nonfinite=False)._for_driver(),
    )
    with _runtime(problem, strict, termination=max_gen(2), seed=11) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="finite"):
            run.step()
        assert run.ledger.charged == 8
    evaluator = ScriptedEvaluator()
    manager = _manager(recording=True)
    algorithm = _ga(problem, cls=_RecordingGA)
    zero = _ps(
        problem,
        algorithm=algorithm,
        n_candidates=6,
        n_select=2,
        manager=manager,
        evaluation_planner=TopKEvaluation(0)._for_driver(),
    )
    with _runtime(problem, zero, evaluator, termination=max_gen(1), seed=11) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (1, 8, 0)
        assert algorithm.tells == []
        assert len(obs.archive) == 8
        assert len(evaluator.submitted) == 1
        assert manager.ends == [(1, 8)]
    too_large = _ps(
        problem,
        n_candidates=4,
        n_select=2,
        evaluation_planner=TopKEvaluation(5)._for_driver(),
    )
    with _runtime(problem, too_large, termination=max_gen(2), seed=11) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="within the score vector"):
            run.step()
        assert run.ledger.charged == 8 and run.optimization.decision_count == 0


@pytest.mark.parametrize("kind", ["ga", "pso"])
def test_split_reversed_and_streaming_partial_match_sync(kind: str) -> None:
    observations = []
    for mode in ("sync", "reversed", "partial"):
        problem = _problem()
        algorithm = _ga(problem) if kind == "ga" else PSO()._for_driver()
        evaluator = {
            "sync": SerialEvaluator(),
            "reversed": ReversedDelivery(),
            "partial": _PartialEvaluator(),
        }[mode]
        manager = _manager(recording=True)
        n_select = 3 if kind == "ga" else 5
        with _runtime(
            problem,
            _ps(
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
                assert run.step() is StepStatus.ADVANCED
                evaluator.reverse = True
                assert _drive(run)[-1] is StepStatus.FINISHED
                assert evaluator.delivered == [1, 2, 4, 3]
            else:
                assert _drive(run)[-1] is StepStatus.FINISHED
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
            _same(
                getattr(observations[0], name),
                getattr(other, name),
                ("x", "f", "g", "cv", "objective_source", "id"),
            )


@pytest.mark.parametrize("kind", ["ga", "pso"])
def test_hard_budget_keeps_candidate_pool_for_default_planner(kind: str) -> None:
    problem = _problem()
    log: list[np.ndarray] = []
    surrogate = _FaultyRBF(GaussianKernel(), log=log)
    algorithm = _ga(problem, cls=_RecordingGA) if kind == "ga" else PSO()._for_driver()
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _ps(
            problem,
            algorithm=algorithm,
            manager=_manager(surrogate),
            n_candidates=10,
            n_select=3,
        ),
        evaluator,
        termination=max_gen(5),
        seed=11,
        hard_max_fe=9,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert obs.finish_reason == "hard_max_fe"
        assert obs.fe == 9 and len(obs.archive) == 9
        assert len(evaluator.submitted[1].candidate_ids) == 1
        assert log[-1].shape[0] == (10 if kind == "ga" else 5)
        if kind == "ga":
            assert algorithm.asks == [10]


def test_explicit_planner_refusals_before_issuing() -> None:
    problem = _problem()
    refusals = [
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
    ]
    for build, message in refusals:
        evaluator = ScriptedEvaluator()
        with _runtime(
            problem,
            _ps(problem, evaluation_planner=_ContractPlanner(build)),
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
    explicit = _ps(
        problem,
        evaluation_planner=TopKEvaluation(3)._for_driver(),
    )
    with _runtime(
        problem,
        explicit,
        evaluator,
        termination=max_gen(3),
        seed=41,
        hard_max_fe=9,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="may evaluate 1"):
            run.step()
        assert run.ledger.charged == 8 and len(evaluator.submitted) == submitted


def test_partial_and_full_failure_with_true_only_feedback() -> None:
    problem = _problem()
    algorithm = _ga(problem, cls=_RecordingGA)
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = [("partial", 2), ("fail", 0)]
    manager = _manager(recording=True)
    with _runtime(
        problem,
        _ps(problem, algorithm=algorithm, manager=manager),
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
        assert all(source == _TRUE for source in _sources(obs.archive))
        assert manager.ends == [(1, 10)]
    algorithm = _ga(problem, cls=_RecordingGA)
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = [("fail", 0)]
    manager = _manager(recording=True)
    with _runtime(
        problem,
        _ps(problem, algorithm=algorithm, manager=manager),
        evaluator,
        termination=max_gen(2),
        seed=29,
        on_failure="skip",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        before = _ids(run.optimization.observation.population)
        assert run.step() is StepStatus.ADVANCED
        obs = run.optimization.observation
        assert (obs.fe, len(obs.archive), run.optimization.decision_count) == (11, 8, 1)
        assert algorithm.tells == []
        assert _ids(obs.population) == before
        assert manager.ends == [(1, 8)]
    manager = _manager(recording=True)
    algorithm = _ga(problem, cls=_RecordingGA)
    with _runtime(
        problem,
        _ps(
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
def test_mixed_feedback_falls_back_to_predictions_by_id(mode: str) -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = (
        [("partial", 2), ("fail", 0)] if mode == "partial" else [("fail", 0)]
    )
    feedback = _RecordingFeedback()
    predictions: list[np.ndarray] = []
    surrogate = _FaultyRBF(GaussianKernel(), outputs=predictions)
    manager = _manager(surrogate, recording=True)
    algorithm = _ga(problem, cls=_RecordingGA)
    with _runtime(
        problem,
        _ps(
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
            assert source.count(_TRUE) == 2
            assert source.count(_SURROGATE) == 8
        else:
            successful = []
            assert evaluated == []
            assert source.count(_TRUE) == 0
            assert source.count(_SURROGATE) == 10
        surrogate_ids = [
            candidate_id
            for candidate_id, code in zip(ids, source, strict=True)
            if code == _SURROGATE
        ]
        assert set(surrogate_ids) == set(ids) - set(successful)
        for row, (candidate_id, code) in enumerate(zip(ids, source, strict=True)):
            if code == _SURROGATE:
                assert np.isfinite(values[row])
                assert values[row] == pytest.approx(pred_by_id[candidate_id])
        assert len(algorithm.tells) == 1 and len(algorithm.tells[0]) == 10
        assert all(source == _TRUE for source in _sources(obs.archive))
        assert len(obs.archive) == (10 if mode == "partial" else 8)
        assert manager.ends == [(1, len(obs.archive))]


def test_retry_after_predict_post_fit_tell_and_end_failures() -> None:
    for failing in ("predict", "post_fit", "tell", "on_generation_end"):
        problem = _problem()
        algorithm = _ga(problem, cls=_RecordingGA)
        surrogate = _FaultyRBF(GaussianKernel())
        manager = _manager(surrogate)
        if failing == "predict":
            surrogate.predict_failures = [1]
        elif failing == "post_fit":
            surrogate.post_fit_failures = [1]
        elif failing == "tell":
            algorithm.fail_tell_at = [1]
        else:
            manager = _FaultyGlobalManager(
                surrogate=manager.surrogate,
                training_set=manager.training_set,
                accuracy_evaluator=manager.accuracy_evaluator,
                end_failures=[1],
            )
        evaluator = ScriptedEvaluator()
        with _runtime(
            problem,
            _ps(problem, algorithm=algorithm, manager=manager),
            evaluator,
            termination=max_gen(3),
            seed=59,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            population = _ids(run.optimization.observation.population)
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
            assert _ids(run.optimization.observation.population) == population
            assert surrogate.post_fit_count == 0 and surrogate.n_features_in_ is None
            assert run.step() is StepStatus.ADVANCED
            assert run.ledger.charged == 11 and len(evaluator.submitted) == 2
            assert surrogate.post_fit_count == 1 and surrogate.n_features_in_ == 2


def test_count_parameter_updates_and_explicit_planner_interaction() -> None:
    problem = _problem()
    algorithm = _ga(problem, cls=_RecordingGA)
    strategy = _ps(problem, algorithm=algorithm, n_candidates=10, n_select=3)
    with _runtime(problem, strategy, termination=max_gen(10), seed=61) as run:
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
    explicit = TopKEvaluation(2)._for_driver()
    algorithm = _ga(problem, cls=_RecordingGA)
    strategy = _ps(
        problem,
        algorithm=algorithm,
        n_candidates=10,
        n_select=3,
        evaluation_planner=explicit,
    )
    evaluator = ScriptedEvaluator()
    with _runtime(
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
    problem = _problem()
    invalid = (0, -1, True, np.bool_(True), 1.5, "3", None, np.nan, np.inf)
    for name in ("n_candidates", "n_select"):
        for bad in invalid:
            strategy = _ps(problem)
            with _runtime(problem, strategy, termination=max_gen(2), seed=63) as run:
                assert run.step() is StepStatus.ADVANCED
                position = run.tree.position_of(strategy)
                with pytest.raises(ReplacementRejectedError) as raised:
                    run.request(SetParameter(position, name, bad))
                    run.step()
                assert raised.value.recoverable is False and run.fatal is True
                assert raised.value.diagnostics[0].code == "parameter_change_refused"
                assert (strategy.n_candidates, strategy.n_select) == (10, 3)
    for first, second in ((12, 0), (0, 2)):
        strategy = _ps(problem)
        with _runtime(problem, strategy, termination=max_gen(2), seed=63) as run:
            assert run.step() is StepStatus.ADVANCED
            position = run.tree.position_of(strategy)
            with pytest.raises(ReplacementRejectedError) as raised:
                run.request(SetParameter(position, "n_candidates", first))
                run.request(SetParameter(position, "n_select", second))
                run.step()
            assert raised.value.recoverable is False and run.fatal is True
            assert raised.value.diagnostics[0].code == "parameter_change_refused"
            assert (strategy.n_candidates, strategy.n_select) == (10, 3)


def test_child_replacements_strategy_switches_and_fixed_attribute_refusal() -> None:
    problem = _problem()
    strategy = _ps(problem)
    with _runtime(problem, strategy, termination=max_gen(10), seed=71) as run:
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
        replacement_algorithm = _ga(problem, cls=_RecordingGA)
        replacement_manager = _manager(recording=True)
        replacement_acquisition = MeanPrediction(direction=problem.direction)
        replacement_planner = TopKEvaluation(4)._for_driver()
        replacement_feedback = _RecordingFeedback()
        for old, new in (
            (strategy.algorithm, replacement_algorithm),
            (strategy.surrogate_manager, replacement_manager),
            (strategy.acquisition, replacement_acquisition),
            (strategy.evaluation_planner, replacement_planner),
            (strategy.feedback_builder, replacement_feedback),
        ):
            run.request(ReplaceComponent(run.tree.position_of(old), new))
        assert run.step() is StepStatus.ADVANCED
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
        replacement_ib = _ib(problem)
        run.request(ReplaceComponent(run.tree.position_of(strategy), replacement_ib))
        assert run.step() is StepStatus.ADVANCED
        assert run.optimization.root.strategy is replacement_ib
        assert run.ledger.charged == 17
        replacement_ps = _ps(problem, n_candidates=6, n_select=2)
        run.request(
            ReplaceComponent(run.tree.position_of(replacement_ib), replacement_ps)
        )
        assert run.step() is StepStatus.ADVANCED
        assert run.optimization.root.strategy is replacement_ps
        assert run.ledger.charged == 19


def test_waiting_step_applies_queued_count_and_manager_changes() -> None:
    problem = _problem()
    evaluator = _HeldEvaluator()
    strategy = _ps(problem)
    with _runtime(
        problem, strategy, evaluator, termination=max_gen(4), seed=101
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        old_manager = strategy.surrogate_manager
        replacement_manager = _manager(recording=True)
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
        assert strategy.surrogate_manager is replacement_manager
        assert run.ledger.charged == 12
        assert len(evaluator.submitted) == 3
        assert len(evaluator.submitted[-1].candidate_ids) == 1
        assert replacement_manager.ends == [(2, 12)]


def test_empty_population_empty_candidates_and_empty_plan_counts() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    algorithm = _ga(problem, cls=_RecordingGA)
    with _runtime(
        problem,
        _ps(problem, algorithm=algorithm),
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
    manager = _manager(recording=True)
    with _runtime(
        problem,
        _ps(problem, algorithm=_ga(problem, cls=_EmptyGA), manager=manager),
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
    manager = _manager(recording=True)
    with _runtime(
        problem,
        _ps(
            problem,
            algorithm=_ga(problem),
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
    problem = _problem()
    algorithm, manager = _ga(problem, cls=_RecordingGA), _manager(recording=True)
    strategy = _ps(problem, algorithm=algorithm, manager=manager)
    results = ProposalResults(
        candidates=None,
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
    progress = Progress(step=1, fe=8, decision_count=0, gen=0)
    with pytest.raises(ConfigurationError, match="PreSelectionStrategy"):
        strategy.propose(None, None, progress=progress, limit=None, comparator=None)
    with pytest.raises(ConfigurationError, match="PreSelectionStrategy"):
        strategy.apply_results(results, None, None, progress=progress, comparator=None)
    with _runtime(
        problem,
        _ps(problem, feedback_builder=_UnknownCandidateFeedback()),
        termination=max_gen(2),
        seed=47,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="did not evaluate"):
            run.step()
        assert run.optimization.decision_count == 0
    with _runtime(
        problem,
        _ps(
            problem,
            algorithm=_short_pso(problem),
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
    problem = _problem()
    with _runtime(
        problem,
        _ps(
            problem,
            evaluation_planner=_ContractPlanner(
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
    problem = _problem()
    mean = MeanPrediction()
    strategy = _ps(problem, acquisition=mean)
    assert strategy.acquisition is mean
    assert getattr(mean, "direction", None) is None
    with _runtime(problem, strategy, termination=max_gen(1), seed=71) as run:
        assert run.step() is StepStatus.ADVANCED
        assert mean.direction.tolist() == [-1.0]
    kept = MeanPrediction(direction=np.array([1.0]))
    kept_strategy = _ps(problem, acquisition=kept)
    assert kept_strategy.acquisition is kept
    with _runtime(problem, kept_strategy, termination=max_gen(1), seed=71) as run:
        assert run.step() is StepStatus.ADVANCED
        assert kept.direction.tolist() == [1.0]
    insensitive = WinRateAcquisition()
    assert _ps(problem, acquisition=insensitive).acquisition is insensitive
    child_a, child_b = MeanPrediction(), MeanPrediction()
    composite = CompositeAcquisition(
        {"a": child_a, "b": child_b}, combine_fn=product_combine
    )
    manager = CompositeSurrogateManager(
        {
            "a": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "b": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
        }
    )._for_driver()
    copied = _ps(problem, acquisition=composite, manager=manager)
    assert copied.acquisition is composite
    assert composite.acquisitions["a"] is child_a
    assert composite.acquisitions["b"] is child_b
    assert getattr(child_a, "direction", None) is None
    assert getattr(child_b, "direction", None) is None
    with _runtime(problem, copied, termination=max_gen(1), seed=71) as run:
        assert run.step() is StepStatus.ADVANCED
        for name in ("a", "b"):
            assert composite.acquisitions[name].direction.tolist() == [-1.0]
    unchanged = CompositeAcquisition(
        {
            "a": MeanPrediction(direction=problem.direction),
            "b": WinRateAcquisition(),
        },
        combine_fn=product_combine,
    )
    assert _ps(problem, acquisition=unchanged).acquisition is unchanged
    max_problem = _max_problem()
    lcb = LowerConfidenceBound()
    maximized = _ps(max_problem, acquisition=lcb)
    assert maximized.acquisition is lcb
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
    maximized = _ps(
        max_problem,
        manager=_manager(SklearnGPRSurrogate()),
        acquisition=lcb,
    )
    with _runtime(max_problem, maximized, termination=max_gen(1), seed=79) as run:
        assert run.step() is StepStatus.ADVANCED
        directed = lcb.evaluate(x, prediction, None, rng=rng, progress=progress)
        assert lcb.direction.tolist() == [1.0]
    assert not np.allclose(undirected.scores, directed.scores)
    assert np.argmax(undirected.scores) == 0
    assert np.argmax(directed.scores) == 1
    observations = []
    for replace in (False, True):
        strategy = _ps(
            max_problem,
            algorithm=_ga(max_problem, deterministic=True),
            manager=_manager(SklearnGPRSurrogate()),
            acquisition=LowerConfidenceBound(),
        )
        with _runtime(max_problem, strategy, termination=max_gen(1), seed=79) as run:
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
        _same(
            getattr(observations[0], name),
            getattr(observations[1], name),
            ("x", "f", "g", "cv", "objective_source", "id"),
        )


def test_permutation_run_and_default_encoder_diagnostics() -> None:
    problem = _permutation_problem()
    strategy = _ps(
        problem,
        algorithm=_genome_algorithm(problem),
        n_candidates=8,
        n_select=2,
    )
    diagnostic = _encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.WARNING,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    assert "framework default" in diagnostic[0].message
    with _runtime(
        problem,
        strategy,
        initializer=GenomeInitializer(6, 4),
        termination=max_gen(2),
        seed=7,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert run.optimization.observation.fe == 10
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )
    for problem, severity in (
        (_problem(), Severity.INFO),
        (_sequence_problem(), Severity.WARNING),
    ):
        strategy = _ps(problem, algorithm=_genome_algorithm(problem))
        diagnostic = _encoder_diagnostics(strategy, problem)
        assert (
            len(diagnostic) == 1
            and diagnostic[0].code == "feature_encoder_default_selected"
        )
        assert diagnostic[0].severity is severity
        assert diagnostic[0].path == Position.parse("strategy")
        assert "framework default" in diagnostic[0].message
    object_problem = _missing_encoder_problem()
    strategy = PreSelectionStrategy(4, 2)._for_driver(
        algorithm=_ga(_problem()),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
    )
    assert _preparation_errors(strategy, object_problem)


def test_feature_encoder_priority_validation_and_single_encoding() -> None:
    problem = _problem()
    space_encoder, explicit = _ScaleEncoder([2.0, 2.0]), _ScaleEncoder([3.0, 3.0])
    problem.space.services.register("FeatureEncoder", space_encoder)
    log: list[np.ndarray] = []
    strategy = _ps(
        problem,
        manager=_manager(_FaultyRBF(GaussianKernel(), log=log)),
        feature_encoder=explicit,
    )
    assert strategy.feature_encoder is explicit
    assert _encoder_diagnostics(strategy, problem) == ()
    with _runtime(problem, strategy, termination=max_gen(1), seed=19) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert explicit.calls == 2
        assert explicit.inputs[0].shape == (10, 2)
        assert explicit.inputs[1].shape == (8, 2)
        np.testing.assert_allclose(log[0], explicit.inputs[0] * explicit.scale)
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls == 0
    service = _ps(problem)
    assert service.feature_encoder is None
    assert _encoder_diagnostics(service, problem) == ()
    with _runtime(problem, service, termination=max_gen(1), seed=19) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls > 0
    for problem, bad in (
        (_problem(), object()),
        (_problem(), SimpleNamespace(encode=3)),
    ):
        assert _preparation_errors(_ps(problem, feature_encoder=bad), problem)
        problem.space.services.register("FeatureEncoder", bad)
        assert _preparation_errors(_ps(problem), problem)
    valid_space = _problem()
    space_service = _ScaleEncoder([1.0, 1.0])
    valid_space.space.services.register("FeatureEncoder", space_service)
    assert _preparation_errors(_ps(valid_space, feature_encoder=object()), valid_space)
    service = _ps(valid_space)
    assert service.feature_encoder is None
    with _runtime(valid_space, service, termination=max_gen(1), seed=19) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
    assert space_service.scale.tolist() == [1.0, 1.0] and space_service.calls > 0


def test_surrogate_predict_receives_population_and_progress() -> None:
    problem = _problem()
    seen: list[tuple[int, int]] = []
    surrogate = _FaultyRBF(GaussianKernel(), progress_log=seen)
    manager = GlobalSurrogateManager(
        surrogate, TopKBipartitionSet(source="population", top_ratio=0.5)
    )._for_driver()
    with _runtime(
        problem,
        _ps(problem, manager=manager),
        termination=max_gen(2),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
    assert seen == [(0, 0), (1, 1)]


def test_acquisition_receives_progress_with_beta_schedule() -> None:
    problem = _problem()
    acquisition = LowerConfidenceBound(beta_schedule=gp_ucb_beta_schedule(100))
    strategy = _ps(
        problem,
        manager=_manager(SklearnGPRSurrogate()),
        acquisition=acquisition,
    )
    with _runtime(problem, strategy, termination=max_gen(1), seed=89) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert run.ledger.charged == 11
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )

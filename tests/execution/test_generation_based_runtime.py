"""The generation-based strategy on the driven runtime."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_direct_runtime import EmptyPlan, ReversedDelivery, TwoCandidates
from test_driver import ScriptedEvaluator
from test_genome_ga_pso_runtime import _swarm
from test_individual_based_runtime import (
    _IMPUTED,
    _SURROGATE,
    _TRUE,
    _X,
    _drive,
    _EmptyGA,
    _encoder_diagnostics,
    _FaultyGlobalManager,
    _FaultyRBF,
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
from test_pre_selection_runtime import _RecordingSwarm
from test_steady_state_runtime import (
    _ContractPlanner,
    _CountingSwarm,
    _HeldEvaluator,
    _MeanCrossover,
    _RecordingGA,
    _ShiftMutation,
    _UnknownCandidateFeedback,
)
from test_surrogate_manager_runtime import RecordingComparison

from saealib import (
    GA,
    CrossoverBLXAlpha,
    DirectStrategy,
    GenerationBasedStrategy,
    MutationUniform,
    PreSelectionStrategy,
    RandomInitializer,
    SequentialSelection,
    SerialEvaluator,
    Termination,
    TruncationSelection,
    max_gen,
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
from saealib.acquisition.base import _UNSET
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
from saealib.execution.ledger import EvaluationPlan as LedgerEvaluationPlan
from saealib.execution.ledger import PlannedEvaluation
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.policies.evaluation import (
    EvaluateAll,
    RatioEvaluation,
    TopKEvaluation,
    _EvaluateAllComponent,
)
from saealib.policies.feedback import (
    ComparatorWorstFallback,
    MixedFeedback,
    NoFeedback,
    PredictedFeedback,
    TrueOnlyFeedback,
)
from saealib.strategies.gb import _GenerationBasedStrategyComponent
from saealib.surrogate import (
    CompositeSurrogateManager,
    ConstraintObjectiveSet,
    GlobalSurrogateManager,
    KNNObjectiveSet,
    LocalSurrogateManager,
    PairwiseSurrogateManager,
    RBFSurrogate,
    SklearnGPRSurrogate,
    TopKBipartitionSet,
)
from saealib.surrogate.accuracy import KFoldAccuracyEvaluator
from saealib.surrogate.manager import product_combine
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.rbf_kernels import GaussianKernel

_DEFAULT = object()


class _RecordingAcquisition(AcquisitionFunction):
    direction_sensitive = False

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int, int, int]] = []

    def evaluate(
        self, candidates_x, prediction, archive, rng=None, *, prepared=_UNSET, progress
    ) -> AcquisitionResult:
        del archive, rng, prepared
        self.calls.append(
            (
                progress.step,
                progress.fe,
                progress.decision_count,
                progress.gen,
                len(candidates_x),
            )
        )
        return AcquisitionResult(scores=-prediction.value[:, 0].astype(np.float64))


class _RecordingGlobalManager(_FaultyGlobalManager):
    def __init__(
        self,
        *,
        end_failures: Any = (),
        predict_failures: Any = (),
        **options: Any,
    ) -> None:
        super().__init__(end_failures=end_failures, **options)
        self.fits: list[tuple[int, int, int, int, int, int | None]] = []
        self.predicts: list[tuple[int, int, int, int, bool, int, int | None]] = []
        self.predict_failures = list(predict_failures)

    def fit(
        self,
        archive,
        *,
        population=None,
        comparator=None,
        feature_encoder=None,
        progress=None,
    ) -> None:
        self.fits.append(
            (
                progress.step,
                progress.fe,
                progress.decision_count,
                progress.gen,
                len(archive),
                None if population is None else len(population),
            )
        )
        super().fit(
            archive,
            population=population,
            comparator=comparator,
            feature_encoder=feature_encoder,
            progress=progress,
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
        progress=None,
    ):
        self.predicts.append(
            (
                progress.step,
                progress.fe,
                progress.decision_count,
                progress.gen,
                bool(refit),
                len(candidates_x),
                None if population is None else len(population),
            )
        )
        ordinal = len(self.predicts)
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
            progress=progress,
        )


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
    )._for_driver()
    return _RecordingGlobalManager(
        surrogate=base.surrogate,
        training_set=base.training_set,
        accuracy_evaluator=base.accuracy_evaluator,
        end_failures=end_failures,
        predict_failures=predict_failures,
    )


def _gb(
    problem: Any,
    *,
    gen_ctrl: Any = 2,
    algorithm: Any = None,
    manager: Any = _DEFAULT,
    acquisition: Any = _DEFAULT,
    **options: Any,
) -> Any:
    return GenerationBasedStrategy(gen_ctrl)._for_driver(
        algorithm=_ga(problem) if algorithm is None else algorithm,
        surrogate_manager=_manager() if manager is _DEFAULT else manager,
        acquisition=MeanPrediction() if acquisition is _DEFAULT else acquisition,
        **options,
    )


def _assert_same_run(left: Any, right: Any) -> None:
    for name in ("population", "archive", "pareto_archive"):
        _same(
            getattr(left, name),
            getattr(right, name),
            ("x", "f", "g", "cv", "objective_source"),
        )


def test_builtin_ga_rbf_run_completes_with_counts_and_hooks() -> None:
    problem = _problem()
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    strategy = _gb(problem, manager=manager, acquisition=acquisition)
    diagnostic = _encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.INFO,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    with _runtime(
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
            assert all(source == _TRUE for source in _sources(collection))
        pop = run.optimization.observation.population
        assert set(_sources(pop)) <= {_TRUE, _SURROGATE}
        for row, source in enumerate(_sources(pop)):
            if source == _TRUE:
                assert pop.get_array("f")[row, 0] == pytest.approx(
                    float(np.sum(pop.get_array("x")[row] ** 2))
                )
    assert manager.fits == [
        (1, 8, 0, 0, 8, 5),
        (2, 13, 1, 3, 13, 5),
        (3, 18, 2, 6, 18, 5),
    ]
    assert acquisition.calls == [
        (1, 8, 0, 1, 5),
        (1, 8, 0, 2, 5),
        (2, 13, 1, 4, 5),
        (2, 13, 1, 5, 5),
        (3, 18, 2, 7, 5),
        (3, 18, 2, 8, 5),
    ]
    assert [entry[3] for entry in manager.predicts] == [1, 2, 4, 5, 7, 8]
    assert manager.ends == [(3, 13), (6, 18), (9, 23)]


def test_gen_ctrl_zero_with_and_without_surrogate_children() -> None:
    problem = _problem()
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    with _runtime(
        problem,
        _gb(problem, gen_ctrl=0, manager=manager, acquisition=acquisition),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        seed=19,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert (run.optimization.observation.gen, run.ledger.charged) == (2, 18)
    assert manager.fits == []
    assert manager.predicts == []
    assert acquisition.calls == []
    assert manager.ends == [(1, 13), (2, 18)]
    with _runtime(
        problem,
        _gb(problem, gen_ctrl=0, manager=None, acquisition=None),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        seed=19,
    ) as bare:
        assert _drive(bare)[-1] is StepStatus.FINISHED
        component = bare.optimization.root.strategy
        assert component.feature_encoder is None
        assert _encoder_diagnostics(component, problem) == ()
        assert (bare.optimization.observation.gen, bare.ledger.charged) == (2, 18)


def test_local_manager_records_post_fit_progress_and_keeps_loo_accuracy() -> None:
    problem = _problem()
    gens: list[int] = []
    surrogate = RBFSurrogate(GaussianKernel()).with_post_fit(
        lambda train_x, train_y, progress: gens.append(progress.gen)
    )
    manager = LocalSurrogateManager(
        surrogate,
        KNNObjectiveSet(5),
        accuracy_evaluator=KFoldAccuracyEvaluator(n_splits=3),
    )._for_driver()
    with _runtime(
        problem,
        _gb(problem, manager=manager),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=23,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert (run.optimization.observation.gen, run.optimization.observation.fe) == (
            3,
            13,
        )
        assert manager.last_accuracy is not None
        assert manager.last_accuracy.n_samples == 8
    assert gens == [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]


def test_constrained_composite_manager_and_pairwise_feedback_refusal() -> None:
    problem = _problem(constrained=True)
    composite = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(SklearnGPRSurrogate()),
            "constraint": GlobalSurrogateManager(
                SklearnGPRSurrogate(),
                training_set=ConstraintObjectiveSet(),
            ),
        }
    )._for_driver()
    acquisition = CompositeAcquisition(
        {"objective": MeanPrediction(), "constraint": ProductOfFeasibility()},
        combine_fn=product_combine,
    )
    with _runtime(
        problem,
        _gb(problem, manager=composite, acquisition=acquisition),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=29,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        for collection in (obs.archive, obs.pareto_archive):
            assert all(source == _TRUE for source in _sources(collection))
            for row in range(len(collection)):
                expected = float(np.sum(collection.get_array("x")[row]))
                assert collection.get_array("g")[row, 0] == pytest.approx(expected)
                assert collection.get_array("cv")[row] == pytest.approx(
                    max(0.0, expected)
                )
        assert _SURROGATE in _sources(obs.population)
        for row, code in enumerate(_sources(obs.population)):
            if code == _SURROGATE:
                assert obs.population.get_array("g")[row, 0] == 0.0
                assert obs.population.get_array("cv")[row] == 0.0
    problem = _problem()
    pairwise = PairwiseSurrogateManager(RecordingComparison())._for_driver()
    with _runtime(
        problem,
        _gb(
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


def test_permutation_run_diagnostics_and_object_space_assembly() -> None:
    problem = _permutation_problem()
    strategy = _gb(
        problem,
        algorithm=_genome_algorithm(problem),
    )
    diagnostic = _encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.WARNING,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    with _runtime(
        problem,
        strategy,
        initializer=GenomeInitializer(8, 5),
        termination=max_gen(3),
        seed=37,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )
    object_problem = _missing_encoder_problem()
    with_manager = _gb(object_problem, algorithm=_ga(_problem()), manager=_manager())
    assert _preparation_errors(with_manager, object_problem)
    bare = _gb(
        object_problem,
        gen_ctrl=0,
        algorithm=_ga(_problem()),
        manager=None,
        acquisition=None,
    )
    assert (
        bare.feature_encoder is None
        and _encoder_diagnostics(bare, object_problem) == ()
    )


def test_pso_gen_ctrl_two_completes_with_true_population() -> None:
    problem = _problem()
    with _runtime(
        problem,
        _gb(problem, algorithm=_swarm(problem)),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(6),
        seed=41,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (6, 18, 2)
        assert all(source == _TRUE for source in _sources(obs.population))
        assert np.isfinite(obs.population.get_array("pbest_f")).all()


def test_driven_generation_based_matches_public_run_on_fixed_inputs(
    monkeypatch,
) -> None:
    def fixed_uniform(problem, rng, count):
        del problem, rng
        return _X[:count].copy()

    monkeypatch.setattr("saealib.execution.initializer._uniform_samples", fixed_uniform)
    for gen_ctrl in (0, 2):
        problem = _problem()

        def algorithm():
            return GA(
                _MeanCrossover(),
                _ShiftMutation(),
                SequentialSelection(),
                TruncationSelection(),
            )

        evaluator_public = ScriptedEvaluator()
        public = (
            PublicOptimizer(problem, seed=11)
            .set_initializer(RandomInitializer(8, 5))
            .set_algorithm(algorithm())
            .set_surrogate_manager(
                GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))
            )
            .set_acquisition(MeanPrediction())
            .set_strategy(GenerationBasedStrategy(gen_ctrl=gen_ctrl))
            .set_evaluator(evaluator_public)
            .set_termination(Termination(max_gen(2 * (gen_ctrl + 1))))
        )
        public_state = public.run()
        evaluator_driven = ScriptedEvaluator()
        with _runtime(
            problem,
            _gb(
                problem,
                gen_ctrl=gen_ctrl,
                algorithm=_ga(problem, deterministic=True),
            ),
            evaluator_driven,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(2 * (gen_ctrl + 1)),
            seed=11,
        ) as run:
            assert _drive(run)[-1] is StepStatus.FINISHED
            obs = run.optimization.observation
            assert (obs.gen, obs.fe, obs.decision_count) == (
                public_state.gen,
                public_state.fe,
                public_state.decision_count,
            )
            public_submitted = [
                request.candidate_ids.tolist() for request in evaluator_public.submitted
            ]
            driven_submitted = [
                request.candidate_ids.tolist()
                for request in evaluator_driven.submitted[1:]
            ]
            assert driven_submitted == public_submitted
            if gen_ctrl == 2:
                assert driven_submitted == [
                    [18, 19, 20, 21, 22],
                    [33, 34, 35, 36, 37],
                ]
            for name in ("population", "archive", "pareto_archive"):
                _same(
                    getattr(obs, name),
                    getattr(public_state, name),
                    ("x", "f", "g", "cv", "objective_source"),
                )


def test_inner_predict_and_acquisition_receive_inner_progress_and_population() -> None:
    problem = _problem()
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    with _runtime(
        problem,
        _gb(problem, manager=manager, acquisition=acquisition),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=43,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
    assert manager.fits == [(1, 8, 0, 0, 8, 5)]
    assert manager.predicts == [
        (1, 8, 0, 1, False, 5, 5),
        (1, 8, 0, 2, False, 5, 5),
    ]
    assert acquisition.calls == [(1, 8, 0, 1, 5), (1, 8, 0, 2, 5)]


def test_proposal_predictions_none_children_and_explicit_predicted_feedback() -> None:
    problem = _problem()
    strategy = _gb(problem)
    with _runtime(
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
        progress = Progress(step=1, fe=8, decision_count=0, gen=0)
        population = run.optimization.published.population.extract(
            np.arange(len(run.optimization.published.population))
        )
        archive = run.optimization.published.archive.extract(
            np.arange(len(run.optimization.published.archive))
        )
        proposal = strategy.propose(
            population,
            archive,
            progress=progress,
            limit=None,
            comparator=run.optimization.root.comparator,
        )
        assert proposal.predictions is None
        assert proposal.generations == 3
    with _runtime(
        problem,
        _gb(problem, feedback_builder=PredictedFeedback()),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=47,
    ) as refused:
        assert refused.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="objective channel"):
            refused.step()


@pytest.mark.parametrize("kind", ["ga", "pso"])
def test_split_reversed_and_partial_deliveries_match_sync(kind: str) -> None:
    observations = []
    acquisitions = []
    for mode in ("sync", "reversed", "partial"):
        problem = _problem()
        algorithm = _ga(problem) if kind == "ga" else _swarm(problem)
        evaluator = {
            "sync": SerialEvaluator(),
            "reversed": ReversedDelivery(),
            "partial": _PartialEvaluator(),
        }[mode]
        acquisition = _RecordingAcquisition()
        with _runtime(
            problem,
            _gb(problem, algorithm=algorithm, acquisition=acquisition),
            evaluator,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(6),
            seed=53,
            **({"max_pending": 2} if mode == "reversed" else {}),
        ) as run:
            if mode == "reversed":
                assert run.step() is StepStatus.ADVANCED
                evaluator.reverse = True
                assert _drive(run)[-1] is StepStatus.FINISHED
                assert evaluator.delivered[:4] == [1, 2, 4, 3]
            else:
                assert _drive(run)[-1] is StepStatus.FINISHED
            observations.append(run.optimization.observation)
            acquisitions.append(acquisition.calls)
    for other in observations[1:]:
        _assert_same_run(observations[0], other)
    assert acquisitions[0] == acquisitions[1] == acquisitions[2]
    assert [call[3] for call in acquisitions[0]] == [1, 2, 4, 5]


def test_waiting_reuses_inner_loop_and_defers_queued_gen_ctrl() -> None:
    problem = _problem()
    evaluator = _HeldEvaluator()
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    strategy = _gb(problem, manager=manager, acquisition=acquisition)
    with _runtime(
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
    assert len(manager.predicts) == 2


@pytest.mark.parametrize("kind", ["ga", "pso"])
@pytest.mark.parametrize("mode", ["partial", "full"])
def test_partial_and_full_failure_with_true_only_feedback(kind: str, mode: str) -> None:
    problem = _problem()
    algorithm = (
        _ga(problem, cls=_RecordingGA)
        if kind == "ga"
        else _swarm(problem, cls=_RecordingSwarm)
    )
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = (
        [("partial", 3), ("fail", 0)] if mode == "partial" else [("fail", 0)]
    )
    manager = _manager(recording=True)
    with _runtime(
        problem,
        _gb(problem, algorithm=algorithm, manager=manager),
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=61,
        on_failure="skip",
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        expected_archive = 11 if mode == "partial" else 8
        assert (obs.gen, obs.fe, obs.decision_count) == (3, 13, 1)
        assert len(obs.archive) == expected_archive
        assert all(source == _TRUE for source in _sources(obs.archive))
        assert manager.ends == [(3, expected_archive)]
        if kind == "ga":
            assert len(algorithm.tells) == (3 if mode == "partial" else 2)
            if mode == "partial":
                assert len(algorithm.tells[-1]) == 3
        else:
            assert algorithm.tells == 2
            assert all(source == _SURROGATE for source in _sources(obs.population))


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

    problem = _problem()
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = [("partial", 3), ("fail", 0)]
    feedback = _RecordingFallback()
    with _runtime(
        problem,
        _gb(problem, feedback_builder=feedback),
        evaluator,
        initializer=RandomInitializer(8, 5),
        on_failure="skip",
        termination=max_gen(3),
        seed=67,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert (run.optimization.gen, len(run.optimization.observation.archive)) == (
            3,
            11,
        )
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )
    assert len(feedback.calls) == 1
    sources, values, fallback = feedback.calls[0]
    assert sources.tolist().count(_TRUE) == 3
    assert sources.tolist().count(_IMPUTED) == 2
    assert _SURROGATE not in sources.tolist()
    for row in np.flatnonzero(sources == _IMPUTED):
        assert np.isfinite(values[row]).all()
        np.testing.assert_allclose(values[row], fallback)
    algorithm = _ga(problem, cls=_RecordingGA)
    manager = _manager(recording=True)
    with _runtime(
        problem,
        _gb(
            problem,
            algorithm=algorithm,
            manager=manager,
            feedback_builder=NoFeedback(),
        ),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=67,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert len(algorithm.tells) == 2
        assert len(run.optimization.observation.archive) == 13
        assert manager.ends == [(3, 13)]
    manager = _manager(recording=True)
    with _runtime(
        problem,
        _gb(problem, manager=manager, evaluation_planner=EmptyPlan()),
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
    with _runtime(
        problem,
        _gb(
            problem,
            gen_ctrl=1,
            feedback_builder=_UnknownCandidateFeedback(),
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
    problem = _problem()
    acquisition = _RecordingAcquisition()
    algorithm = _ga(problem, cls=_RecordingGA)
    with _runtime(
        problem,
        _gb(problem, algorithm=algorithm, acquisition=acquisition),
        ScriptedEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=71,
        hard_max_fe=10,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert (run.optimization.gen, run.ledger.charged) == (3, 10)
        assert algorithm.asks == [5, 5, 2]
        assert acquisition.calls == [(1, 8, 0, 1, 5), (1, 8, 0, 2, 5)]
        assert len(run.optimization.root.strategy.algorithm.tells) == 3
        assert run.step() is StepStatus.FINISHED
        assert run.optimization.finish_reason == "hard_max_fe"
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    with _runtime(
        problem,
        _gb(
            problem,
            algorithm=_swarm(problem),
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
        assert run.optimization.finish_reason == "empty_proposal"
        assert run.ledger.charged == 8
        assert acquisition.calls == []
        assert manager.fits == []
        assert manager.predicts == []
        np.testing.assert_array_equal(
            run.optimization.published.population.get_array("x"), population_x
        )
    acquisition = _RecordingAcquisition()
    with _runtime(
        problem,
        _gb(
            problem,
            algorithm=_swarm(problem),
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
        assert acquisition.calls == [(1, 8, 0, 1, 5), (1, 8, 0, 2, 5)]
        assert run.step() is StepStatus.FINISHED
        assert run.optimization.finish_reason == "hard_max_fe"
    algorithm = _ga(problem, cls=_RecordingGA)
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    strategy = _gb(
        problem, algorithm=algorithm, manager=manager, acquisition=acquisition
    )
    with _runtime(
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
            progress=Progress(step=1, fe=8, decision_count=0, gen=0),
            limit=0,
            comparator=run.optimization.root.comparator,
        )
        assert proposal.generations == 0 and len(proposal.candidates) == 0
        assert algorithm.asks == []
        assert manager.fits == []
        assert manager.predicts == []
        assert acquisition.calls == []


def test_candidates_over_budget_and_explicit_planner_refusals() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _gb(
            problem,
            gen_ctrl=1,
            algorithm=TwoCandidates([[0.5, 0.5], [-0.5, 0.5]]),
        ),
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=73,
        hard_max_fe=9,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="evaluates 2 rows"):
            run.step()
        assert run.ledger.charged == 8 and len(evaluator.submitted) == submitted
    for build, message in (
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
        (
            lambda ids: LedgerEvaluationPlan(
                requests=(PlannedEvaluation(candidate_ids=np.empty(0, dtype=np.int64)),)
            ),
            "empty candidate ID list",
        ),
    ):
        problem = _problem()
        evaluator = ScriptedEvaluator()
        with _runtime(
            problem,
            _gb(
                problem,
                algorithm=TwoCandidates([[0.5, 0.5], [-0.5, 0.5]]),
                evaluation_planner=_ContractPlanner(build),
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
    problem = _problem()
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _gb(
            problem,
            algorithm=_swarm(problem),
            evaluation_planner=_ContractPlanner(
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
    problem = _problem()
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _gb(
            problem,
            algorithm=_swarm(problem),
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
    problem = _problem()
    with _runtime(
        problem,
        _gb(
            problem,
            evaluation_planner=_ContractPlanner(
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
    problem = _problem()
    algorithm, manager = _ga(problem, cls=_RecordingGA), _manager(recording=True)
    strategy = _gb(problem, algorithm=algorithm, manager=manager)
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
    with pytest.raises(ConfigurationError, match="GenerationBasedStrategy"):
        strategy.propose(None, None, progress=progress, limit=None, comparator=None)
    with pytest.raises(ConfigurationError, match="GenerationBasedStrategy"):
        strategy.apply_results(results, None, None, progress=progress, comparator=None)


def test_empty_population_and_empty_candidates_end_with_empty_proposal() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    algorithm = _ga(problem, cls=_RecordingGA)
    with _runtime(
        problem,
        _gb(problem, algorithm=algorithm),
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
    with _runtime(
        problem,
        _gb(problem, algorithm=_ga(problem, cls=_EmptyGA), manager=manager),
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
    algorithm = _swarm(problem, cls=_CountingSwarm)
    manager = _recording_manager()
    acquisition = _RecordingAcquisition()
    strategy = _gb(
        problem, algorithm=algorithm, manager=manager, acquisition=acquisition
    )
    with _runtime(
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
            progress=Progress(step=1, fe=8, decision_count=0, gen=0),
            limit=None,
            comparator=run.optimization.root.comparator,
        )
        assert proposal.generations == 0 and len(proposal.candidates) == 0
    assert algorithm.asks == []
    assert manager.fits == []
    assert manager.predicts == []
    assert acquisition.calls == []


def test_rollback_retry_after_predict_tell_and_generation_end_failures() -> None:
    problem = _problem()
    reference_problem = _problem()
    reference_manager = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        accuracy_evaluator=KFoldAccuracyEvaluator(n_splits=3),
    )._for_driver()
    reference_strategy = _gb(reference_problem, manager=reference_manager)
    with _runtime(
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
        problem = _problem()
        evaluator = ScriptedEvaluator()
        algorithm = _ga(problem, cls=_RecordingGA)
        if stage == "outer_tell":
            algorithm.fail_tell_at = [3]
        surrogate = (
            _FaultyRBF(GaussianKernel(), post_fit_failures=[1])
            if stage == "fit_post_fit"
            else RBFSurrogate(GaussianKernel())
        )
        manager = _recording_manager(
            surrogate=surrogate,
            accuracy=KFoldAccuracyEvaluator(n_splits=3),
            end_failures=[1] if stage == "generation_end" else (),
            predict_failures=[2] if stage == "inner_predict" else (),
        )
        strategy = _gb(problem, algorithm=algorithm, manager=manager)
        with _runtime(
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
            ids_before = _ids(run.optimization.published.population)
            streams_before = run.streams.export_state()
            allocator_before = run.allocator.next_value
            charged_before = run.ledger.charged
            submitted_before = len(evaluator.submitted)
            with pytest.raises(RuntimeError):
                run.step()
            assert run.optimization.gen == 0
            assert _ids(run.optimization.published.population) == ids_before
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
            assert len(manager.predicts) == (2 if stage == "fit_post_fit" else 4)
            assert manager.ends == [(3, 13)]
            _same(
                run.optimization.observation.population,
                reference_population,
                ("x", "f", "g", "cv", "objective_source"),
            )
            _same(
                run.optimization.observation.archive,
                reference_archive,
                ("x", "f", "g", "cv", "objective_source"),
            )


def test_parameter_updates_and_invalid_gen_ctrl_rejections() -> None:
    problem = _problem()
    target = RBFSurrogate(GaussianKernel(), alpha=1e-2)
    strategy = _gb(problem, gen_ctrl=0, manager=_manager(target))
    with _runtime(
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
        problem = _problem()
        rejected = _gb(problem, gen_ctrl=1)
        with _runtime(
            problem,
            rejected,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(10),
            seed=107,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            with pytest.raises(ReplacementRejectedError) as raised:
                run.request(
                    SetParameter(run.tree.position_of(rejected), "gen_ctrl", bad)
                )
                run.step()
            assert raised.value.recoverable is False and run.fatal is True
            assert raised.value.diagnostics[0].code == "parameter_change_refused"
            assert rejected.gen_ctrl == 1
    problem = _problem()
    bare = _gb(problem, gen_ctrl=0, manager=None, acquisition=None)
    with _runtime(
        problem,
        bare,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=109,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(SetParameter(run.tree.position_of(bare), "gen_ctrl", 2))
        with pytest.raises(ReplacementRejectedError) as raised:
            run.step()
        assert raised.value.recoverable is False
        assert isinstance(raised.value.__cause__, ConfigurationError)
        assert bare.gen_ctrl == 0


def test_construction_validation_and_child_combinations() -> None:
    problem = _problem()
    algorithm = _ga(problem)
    manager = _manager()
    acquisition = MeanPrediction()
    for bad in (-1, True, np.bool_(True), np.bool_(False), 1.5, "2", None):
        with pytest.raises(ValidationError, match="gen_ctrl"):
            _GenerationBasedStrategyComponent(
                gen_ctrl=bad,
                algorithm=algorithm,
                surrogate_manager=manager,
                acquisition=acquisition,
            )
    normalized = _GenerationBasedStrategyComponent(
        gen_ctrl=np.int64(2),
        algorithm=algorithm,
        surrogate_manager=manager,
        acquisition=acquisition,
    )
    assert normalized.gen_ctrl == 2 and type(normalized.gen_ctrl) is int
    with pytest.raises(ConfigurationError, match="surrogate_manager"):
        _GenerationBasedStrategyComponent(
            gen_ctrl=2,
            algorithm=algorithm,
            surrogate_manager=None,
            acquisition=acquisition,
        )
    with pytest.raises(ConfigurationError, match="acquisition"):
        _GenerationBasedStrategyComponent(
            gen_ctrl=2,
            algorithm=algorithm,
            surrogate_manager=manager,
            acquisition=None,
        )
    for with_manager, with_acquisition in (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ):
        component = _GenerationBasedStrategyComponent(
            gen_ctrl=0,
            algorithm=algorithm,
            surrogate_manager=_manager() if with_manager else None,
            acquisition=MeanPrediction() if with_acquisition else None,
        )
        assert component.gen_ctrl == 0
        assert component.feature_encoder is None
        diagnostic = _encoder_diagnostics(component, problem)
        if with_manager:
            assert len(diagnostic) == 1
            assert diagnostic[0].code == "feature_encoder_default_selected"
        else:
            assert diagnostic == ()
    with pytest.raises(ConfigurationError, match="surrogate_manager"):
        _GenerationBasedStrategyComponent(
            gen_ctrl=0,
            algorithm=algorithm,
            surrogate_manager=object(),
            acquisition=None,
        )
    with pytest.raises(ConfigurationError, match="acquisition"):
        _GenerationBasedStrategyComponent(
            gen_ctrl=0,
            algorithm=algorithm,
            surrogate_manager=None,
            acquisition=object(),
        )
    mean = MeanPrediction()
    filled = _GenerationBasedStrategyComponent(
        gen_ctrl=0,
        algorithm=algorithm,
        surrogate_manager=None,
        acquisition=mean,
    )
    assert filled.acquisition is mean
    assert getattr(mean, "direction", None) is None
    with _runtime(problem, filled, termination=max_gen(1), seed=7) as run:
        assert run.step() is StepStatus.ADVANCED
        assert mean.direction.tolist() == problem.direction.tolist()


def test_child_replacements_strategy_switches_and_missing_surrogate_refusal() -> None:
    problem = _problem()
    strategy = _gb(problem)
    with _runtime(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(20),
        seed=113,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 13
        replacement_algorithm = _ga(problem, cls=_RecordingGA)
        replacement_manager = _manager(recording=True)
        replacement_acquisition = MeanPrediction(direction=problem.direction)
        replacement_planner = EvaluateAll()._for_driver()
        replacement_feedback = _RecordingFeedback()
        for original, replacement in (
            (strategy.algorithm, replacement_algorithm),
            (strategy.surrogate_manager, replacement_manager),
            (strategy.acquisition, replacement_acquisition),
            (strategy.evaluation_planner, replacement_planner),
            (strategy.feedback_builder, replacement_feedback),
        ):
            run.request(ReplaceComponent(run.tree.position_of(original), replacement))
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
        assert run.ledger.charged == 18
        assert (
            len(replacement_algorithm.tells) == 3
            and len(replacement_feedback.calls) == 1
            and replacement_manager.ends
        )
        replacement_ib = _ib(problem)
        run.request(ReplaceComponent(run.tree.position_of(strategy), replacement_ib))
        assert run.step() is StepStatus.ADVANCED
        assert (
            run.optimization.root.strategy is replacement_ib
            and run.optimization.gen == 7
        )
        replacement_ps = PreSelectionStrategy(6, 2)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
        )
        run.request(
            ReplaceComponent(run.tree.position_of(replacement_ib), replacement_ps)
        )
        assert run.step() is StepStatus.ADVANCED
        assert (
            run.optimization.root.strategy is replacement_ps
            and run.optimization.gen == 8
        )
        replacement_direct = DirectStrategy()._for_driver(algorithm=_ga(problem))
        run.request(
            ReplaceComponent(run.tree.position_of(replacement_ps), replacement_direct)
        )
        assert run.step() is StepStatus.ADVANCED
        assert (
            run.optimization.root.strategy is replacement_direct
            and run.optimization.gen == 9
        )
        replacement_gb = _gb(problem, gen_ctrl=2)
        run.request(
            ReplaceComponent(run.tree.position_of(replacement_direct), replacement_gb)
        )
        assert run.step() is StepStatus.ADVANCED
        assert (
            run.optimization.root.strategy is replacement_gb
            and run.optimization.gen == 12
        )
    problem = _problem()
    bare = _gb(problem, gen_ctrl=0, manager=None, acquisition=None)
    with _runtime(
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
                    _manager(),
                )
            )
        replacement = _gb(problem, gen_ctrl=2)
        run.request(ReplaceComponent(run.tree.position_of(bare), replacement))
        assert run.step() is StepStatus.ADVANCED
        assert (
            run.optimization.root.strategy is replacement and run.optimization.gen == 3
        )
    problem = _problem()
    strategy = _gb(problem)
    with _runtime(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=113,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(
            ReplaceComponent(
                run.tree.position_of(strategy.surrogate_manager),
                None,
            )
        )
        with pytest.raises(ConfigurationError, match="surrogate_manager"):
            run.step()


def test_assembly_roles_defaults_subclass_and_public_component_refusal() -> None:
    problem = _problem()
    with pytest.raises(ConfigurationError, match="surrogate_manager") as refused:
        GenerationBasedStrategy(2)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            acquisition=MeanPrediction(),
        )
    assert "GenerationBasedStrategy" in str(refused.value)
    with pytest.raises(ConfigurationError, match="algorithm") as refused:
        _gb(
            problem,
            algorithm=GA(
                CrossoverBLXAlpha(prob=1.0, alpha=0.4),
                MutationUniform(prob_var=0.5),
                SequentialSelection(),
                TruncationSelection(),
            ),
        )
    assert "GenerationBasedStrategy" in str(refused.value)
    for planner in (EvaluateAll(), RatioEvaluation(0.4), TopKEvaluation(2)):
        with pytest.raises(ConfigurationError, match="evaluation_planner") as refused:
            _gb(problem, evaluation_planner=planner)
        assert "GenerationBasedStrategy" in str(refused.value)
    with pytest.raises(ConfigurationError, match="acquisition") as refused:
        _gb(problem, acquisition=object())
    assert "GenerationBasedStrategy" in str(refused.value)
    with pytest.raises(ConfigurationError, match="feedback") as refused:
        _gb(problem, feedback_builder=object())
    assert "GenerationBasedStrategy" in str(refused.value)
    with pytest.raises(ConfigurationError, match="surrogate_manager") as refused:
        _gb(problem, manager=None)
    assert "GenerationBasedStrategy" in str(refused.value)
    with pytest.raises(ConfigurationError, match="acquisition") as refused:
        _gb(problem, acquisition=None)
    assert "GenerationBasedStrategy" in str(refused.value)

    class DerivedStrategy(GenerationBasedStrategy):
        pass

    with pytest.raises(ConfigurationError, match="_for_driver"):
        DerivedStrategy(2)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
        )
    first, second = _gb(problem), _gb(problem)
    assert isinstance(first.evaluation_planner, _EvaluateAllComponent)
    assert first.evaluation_planner is not second.evaluation_planner
    assert isinstance(first.feedback_builder, TrueOnlyFeedback)
    assert first.feedback_builder is not second.feedback_builder
    planner = EvaluateAll()._for_driver()
    builder = _RecordingFeedback()
    kept = _gb(problem, evaluation_planner=planner, feedback_builder=builder)
    assert kept.evaluation_planner is planner and kept.feedback_builder is builder
    assert first.completion == "complete_batch"
    assert first.supports_async_refill is False
    assert not hasattr(first, "contract")


def test_feature_encoder_priority_validation_and_diagnostics() -> None:
    problem = _problem()
    space_encoder, explicit = _ScaleEncoder([2.0, 2.0]), _ScaleEncoder([3.0, 3.0])
    problem.space.services.register("FeatureEncoder", space_encoder)
    predictions: list[np.ndarray] = []
    strategy = _gb(
        problem,
        manager=_manager(_FaultyRBF(GaussianKernel(), log=predictions)),
        feature_encoder=explicit,
    )
    assert strategy.feature_encoder is explicit
    assert _encoder_diagnostics(strategy, problem) == ()
    with _runtime(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=127,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert explicit.calls == 3
        assert [item.shape for item in explicit.inputs] == [(8, 2), (5, 2), (5, 2)]
        np.testing.assert_allclose(predictions[0], explicit.inputs[1] * explicit.scale)
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls == 0
    service = _gb(problem)
    assert service.feature_encoder is None
    assert _encoder_diagnostics(service, problem) == ()
    with _runtime(
        problem,
        service,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
        seed=127,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls > 0
    for problem, bad in (
        (_problem(), object()),
        (_problem(), SimpleNamespace(encode=3)),
    ):
        assert _preparation_errors(_gb(problem, feature_encoder=bad), problem)
        assert _preparation_errors(
            _gb(
                problem, gen_ctrl=0, manager=None, acquisition=None, feature_encoder=bad
            ),
            problem,
        )
        problem.space.services.register("FeatureEncoder", bad)
        assert _preparation_errors(_gb(problem), problem)
    default_problem = _problem()
    default = _gb(default_problem)
    diagnostic = _encoder_diagnostics(default, default_problem)
    assert (
        len(diagnostic) == 1
        and diagnostic[0].code == "feature_encoder_default_selected"
        and diagnostic[0].severity is Severity.INFO
    )
    assert "framework default" in diagnostic[0].message
    sequence_problem = _sequence_problem()
    sequence = _gb(
        sequence_problem,
        algorithm=_genome_algorithm(sequence_problem),
    )
    assert (
        _encoder_diagnostics(sequence, sequence_problem)[0].severity is Severity.WARNING
    )
    object_problem = _missing_encoder_problem()
    assert _preparation_errors(
        _gb(object_problem, algorithm=_ga(_problem()), manager=_manager()),
        object_problem,
    )


def test_acquisition_direction_reads_bound_problem_and_runtime_replacement() -> None:
    problem = _problem()
    mean = MeanPrediction()
    strategy = _gb(problem, acquisition=mean)
    assert strategy.acquisition is mean
    assert getattr(mean, "direction", None) is None
    with _runtime(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert mean.direction.tolist() == [-1.0]
    kept = MeanPrediction(direction=np.array([1.0]))
    kept_strategy = _gb(problem, acquisition=kept)
    assert kept_strategy.acquisition is kept
    with _runtime(
        problem,
        kept_strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert kept.direction.tolist() == [1.0]
    insensitive = WinRateAcquisition()
    assert _gb(problem, acquisition=insensitive).acquisition is insensitive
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
    copied = _gb(problem, acquisition=composite, manager=manager)
    assert copied.acquisition is composite
    assert composite.acquisitions["a"] is child_a
    assert composite.acquisitions["b"] is child_b
    assert getattr(child_a, "direction", None) is None
    assert getattr(child_b, "direction", None) is None
    with _runtime(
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
            "a": MeanPrediction(direction=problem.direction),
            "b": WinRateAcquisition(),
        },
        combine_fn=product_combine,
    )
    assert _gb(problem, acquisition=unchanged).acquisition is unchanged
    max_problem = _max_problem()
    lcb = LowerConfidenceBound()
    maximized = _gb(max_problem, acquisition=lcb)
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
    maximized = _gb(
        max_problem,
        manager=_manager(SklearnGPRSurrogate()),
        acquisition=lcb,
    )
    with _runtime(
        max_problem,
        maximized,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        directed = lcb.evaluate(x, prediction, None, rng=rng, progress=progress)
        assert lcb.direction.tolist() == [1.0]
    assert not np.allclose(undirected.scores, directed.scores)
    observations = []
    for replace in (False, True):
        strategy = _gb(
            max_problem,
            algorithm=_ga(max_problem, deterministic=True),
            manager=_manager(SklearnGPRSurrogate()),
            acquisition=LowerConfidenceBound(),
        )
        with _runtime(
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
                        LowerConfidenceBound(direction=max_problem.direction),
                    )
                )
            assert run.step() is StepStatus.ADVANCED
            observations.append(run.optimization.observation)
    _assert_same_run(observations[0], observations[1])


def test_full_population_row_count_mismatch_is_refused_before_predict_and_issue() -> (
    None
):
    for gen_ctrl in (0, 2):
        problem = _problem()
        evaluator = ScriptedEvaluator()
        manager = _recording_manager()
        strategy = _gb(
            problem,
            gen_ctrl=gen_ctrl,
            algorithm=_short_pso(problem),
            manager=manager,
        )
        with _runtime(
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
            assert manager.predicts == []
            assert len(manager.fits) == (1 if gen_ctrl == 2 else 0)


def test_missing_acquisition_and_gen_ctrl_zero_manager_removal() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    manager = _recording_manager()
    strategy = _gb(problem, manager=manager)
    with _runtime(
        problem,
        strategy,
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        charged = run.ledger.charged
        submitted = len(evaluator.submitted)
        run.request(ReplaceComponent(run.tree.position_of(strategy.acquisition), None))
        with pytest.raises(ConfigurationError, match="acquisition") as refused:
            run.step()
        assert "GenerationBasedStrategy" in str(refused.value)
        assert manager.fits == []
        assert manager.predicts == []
        assert run.ledger.charged == charged
        assert len(evaluator.submitted) == submitted
    strategy = _gb(problem, gen_ctrl=0, manager=_manager(), acquisition=None)
    with _runtime(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            run.request(SetParameter(run.tree.position_of(strategy), "gen_ctrl", 2))
            run.step()
        assert raised.value.recoverable is False and run.fatal is True
        assert raised.value.diagnostics[0].code == "parameter_change_refused"
        assert isinstance(raised.value.__cause__, ConfigurationError)
        assert "acquisition" in str(raised.value.__cause__)
        assert strategy.gen_ctrl == 0
    manager = _manager(recording=True)
    strategy = _gb(problem, gen_ctrl=0, manager=manager)
    with _runtime(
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
    problem = _problem()
    seen: list[tuple[int, int]] = []
    surrogate = _FaultyRBF(GaussianKernel(), progress_log=seen)
    manager = GlobalSurrogateManager(
        surrogate, TopKBipartitionSet(source="population", top_ratio=0.5)
    )._for_driver()
    with _runtime(
        problem,
        _gb(problem, manager=manager),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(6),
        seed=93,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert (
            run.optimization.observation.gen,
            run.optimization.observation.decision_count,
        ) == (6, 2)
    assert seen == [(0, 0), (3, 1)]


def test_inner_empty_candidates_continue_to_next_generation() -> None:
    problem = _problem()

    class _EmptyFirstAskGA(_RecordingGA):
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

    algorithm = _ga(problem, cls=_EmptyFirstAskGA)
    manager = _recording_manager()
    with _runtime(
        problem,
        _gb(problem, algorithm=algorithm, manager=manager),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=95,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert (run.optimization.observation.gen, run.optimization.observation.fe) == (
            3,
            13,
        )
    assert algorithm.asks == [0, 5, 5]
    assert len(algorithm.tells) == 2
    assert len(manager.fits) == 1
    assert [entry[3] for entry in manager.predicts] == [2]
    assert manager.ends == [(3, 13)]


def test_rollback_restores_local_manager_loo_accuracy() -> None:
    problem = _problem()
    surrogate = RBFSurrogate(GaussianKernel())
    manager = LocalSurrogateManager(
        surrogate,
        KNNObjectiveSet(5),
        accuracy_evaluator=KFoldAccuracyEvaluator(n_splits=3),
    )._for_driver()
    algorithm = _ga(problem, cls=_RecordingGA)
    algorithm.fail_tell_at = [3]
    with _runtime(
        problem,
        _gb(problem, algorithm=algorithm, manager=manager),
        ScriptedEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=99,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        populations_before = _ids(run.optimization.published.population)
        streams_before = run.streams.export_state()
        with pytest.raises(RuntimeError, match="the feedback was refused"):
            run.step()
        assert manager.last_accuracy is None
        assert surrogate._models is None
        assert _ids(run.optimization.published.population) == populations_before
        assert run.streams.export_state() == streams_before
        assert run.ledger.charged == 13
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 13
        assert manager.last_accuracy is not None
        assert manager.last_accuracy.n_samples == 8

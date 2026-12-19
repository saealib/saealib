"""The individual-based strategy and ratio planner on the driven runtime."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from test_direct_runtime import EmptyPlan, FixedRows, ReversedDelivery
from test_driver import ScriptedEvaluator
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
    GenomeGA,
    IndividualBasedStrategy,
    MutationUniform,
    Problem,
    RandomInitializer,
    RatioEvaluation,
    SequentialSelection,
    SerialEvaluator,
    Termination,
    TournamentSelection,
    TruncationSelection,
    max_gen,
)
from saealib._observations import IMPUTED, SURROGATE, TRUE
from saealib.acquisition import (
    AcquisitionResult,
    CompositeAcquisition,
    LowerConfidenceBound,
    MeanPrediction,
    ProductOfFeasibility,
    WinRateAcquisition,
    gp_ucb_beta_schedule,
)
from saealib.algorithms.ga import _GAComponent
from saealib.algorithms.pso import _PSOComponent
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driver import _Runtime
from saealib.execution.driving import (
    Optimizer,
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
from saealib.execution.preparation import preparation_diagnostics
from saealib.operators import OrderCrossover, SwapMutation
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.policies.evaluation import EvaluateAll
from saealib.policies.feedback import (
    OBJECTIVE_SOURCE_CODES,
    ComparatorWorstFallback,
    MixedFeedback,
    NoFeedback,
    TrueOnlyFeedback,
)
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem.constraint import InequalityConstraint
from saealib.space import ObjectSpace, PermutationSpace, SequenceSpace, VectorSpace
from saealib.space.space import RepresentationSpec
from saealib.strategies.ib import _IndividualBasedStrategyComponent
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
from saealib.surrogate.manager import (
    _GlobalSurrogateManagerComponent,
    product_combine,
)
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.rbf_kernels import GaussianKernel

_X = np.array(
    [
        [-2.0, 1.0],
        [0.5, 2.5],
        [1.0, -1.0],
        [2.0, 0.0],
        [3.0, 3.0],
        [-1.0, 4.0],
        [4.0, -4.0],
        [-3.0, -2.0],
    ]
)
_TRUE = int(OBJECTIVE_SOURCE_CODES[TRUE])
_SURROGATE = int(OBJECTIVE_SOURCE_CODES[SURROGATE])
_IMPUTED = int(OBJECTIVE_SOURCE_CODES[IMPUTED])
_FIELDS = (
    "crossover",
    "mutation",
    "parent_selection",
    "survivor_selection",
    "integer_crossover",
    "integer_mutation",
    "categorical_crossover",
    "categorical_mutation",
    "duplicate_elimination",
    "variation_execution",
)


def _sphere(x: Any) -> np.ndarray:
    return np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))])


def _problem(constrained: bool = False) -> Problem:
    constraints = (
        [InequalityConstraint(lambda x: float(np.sum(np.asarray(x, dtype=float))))]
        if constrained
        else []
    )
    return Problem(
        func=_sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
    )


def _max_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([-float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _permutation_problem() -> Problem:
    space = PermutationSpace(5)
    return Problem(
        func=lambda g: np.asarray(
            [float(np.dot(np.asarray(g, dtype=float), np.arange(1, 6)))]
        ),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def _sequence_problem() -> Problem:
    space = SequenceSpace(tuple(range(5)), 2, 4)
    return Problem(
        func=lambda g: np.asarray([float(sum(g))]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def _object_problem() -> Problem:
    return Problem(
        func=lambda g: np.asarray([1.0]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        space=ObjectSpace(RepresentationSpec(kind="sequence")),
    )


class _DimObjectSpace(ObjectSpace):
    @property
    def dim(self) -> int:
        return 2


def _missing_encoder_problem() -> Problem:
    space = _DimObjectSpace(RepresentationSpec(kind="vector"))
    vector_services = VectorSpace(dim=2, lb=[-5.0, -5.0], ub=[5.0, 5.0]).services
    space.services.register("BoundsService", vector_services.require("BoundsService"))
    space.services.register(
        "DenseNumericView", vector_services.require("DenseNumericView")
    )
    return Problem(
        func=_sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


class _EmptyGA(_GAComponent):
    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        return population.empty_like(capacity=0)

    def tell(self, population, offspring, feedback, *, comparator):
        del population, offspring, feedback, comparator


class _FaultyRBF(RBFSurrogate):
    def __init__(
        self,
        *args: Any,
        predict_failures: Any = (),
        post_fit_failures: Any = (),
        log: Any = None,
        outputs: Any = None,
        progress_log: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.predict_failures = list(predict_failures)
        self.post_fit_failures = list(post_fit_failures)
        self.post_fit_count = 0
        self.log = log
        self.outputs = outputs
        self.progress_log = progress_log

    def post_fit(self, train_x, train_y, ctx=None):
        super().post_fit(train_x, train_y, ctx)
        if self.progress_log is not None:
            self.progress_log.append((ctx.gen, ctx.decision_count))
        if self.post_fit_failures:
            self.post_fit_failures.pop(0)
            raise RuntimeError("post_fit failed")
        self.post_fit_count = self.post_fit_count + 1

    def predict(self, test_x):
        if self.log is not None:
            self.log.append(np.array(test_x, dtype=float, copy=True))
        if self.predict_failures:
            self.predict_failures.pop(0)
            raise RuntimeError("predict failed")
        result = super().predict(test_x)
        if self.outputs is not None:
            self.outputs.append(np.array(result.value, dtype=float, copy=True))
        return result


class _FaultyGlobalManager(_GlobalSurrogateManagerComponent):
    def __init__(self, *, end_failures: Any = (), **options: Any) -> None:
        super().__init__(**options)
        self.end_failures = list(end_failures)
        self.ends: list[tuple[int, int]] = []

    def on_generation_end(self, gen: int, archive: Any) -> None:
        super().on_generation_end(gen, archive)
        self.ends = [*self.ends, (gen, len(archive))]
        if self.end_failures:
            self.end_failures.pop(0)
            raise RuntimeError("on_generation_end failed")


class _NaNRegression(RegressionSurrogate):
    def fit(self, train_x, train_y):
        del train_x, train_y

    def predict(self, test_x):
        arr = np.atleast_2d(np.asarray(test_x, dtype=float))
        return SurrogatePrediction.objective(
            value=np.full((len(arr), 1), np.nan), x=arr
        )


class _ScaleEncoder:
    def __init__(self, scale: Any) -> None:
        self.scale = np.asarray(scale, dtype=float)
        self.calls = 0
        self.inputs: list[np.ndarray] = []

    def encode(self, genomes: Any) -> np.ndarray:
        self.calls += 1
        values = np.asarray(getattr(genomes, "array", genomes), dtype=float)
        self.inputs.append(np.array(values, copy=True))
        return values * self.scale


class _RecordingFeedback(MixedFeedback):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[list[int], list[int]]] = []
        self.sources: list[list[int]] = []
        self.values: list[list[float]] = []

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
        self.calls.append(
            (
                np.asarray(result.candidate_ids, dtype=np.int64).tolist(),
                np.asarray(evaluated_indices, dtype=np.int64).tolist(),
            )
        )
        self.sources.append(np.asarray(result.source, dtype=np.uint8).tolist())
        self.values.append(np.asarray(result.f, dtype=float)[:, 0].tolist())
        return result


class _PartialEvaluator(ScriptedEvaluator):
    def submit(self, request, problem):
        handle = super().submit(request, problem)
        if len(self.submitted) == 2:
            self.script[int(request.request_id)] = [
                ("partial", 1),
                ("partial", 1),
                ("complete", 0),
            ]
        return handle


def _ga(
    problem: Problem,
    *,
    cls: type = _GAComponent,
    deterministic: bool = False,
    **options: Any,
) -> Any:
    crossover = (
        _MeanCrossover() if deterministic else CrossoverBLXAlpha(prob=1.0, alpha=0.4)
    )
    mutation = _ShiftMutation() if deterministic else MutationUniform(prob_var=0.5)
    base = GA(
        crossover, mutation, SequentialSelection(), TruncationSelection()
    )._for_driver()
    values = {name: getattr(base, name) for name in _FIELDS}
    return base if cls is _GAComponent and not options else cls(**values, **options)


def _genome_algorithm(problem: Problem) -> Any:
    return GenomeGA(
        OrderCrossover(), SwapMutation(), TournamentSelection(2), TruncationSelection()
    )._for_driver()


def _short_pso(problem: Problem) -> Any:
    base = PSO()._for_driver()

    class ShortSwarm(_PSOComponent):
        _requires_full_population = True

        def ask(self, population, archive, *, n_offspring, comparator):
            full = super().ask(
                population, archive, n_offspring=n_offspring, comparator=comparator
            )
            return full.extract(np.arange(1))

    return ShortSwarm(w=base.w, c1=base.c1, c2=base.c2, v_max=base.v_max)


def _manager(
    surrogate: Any = None, *, recording: bool = False, end_failures: Any = ()
) -> Any:
    surrogate = RBFSurrogate(GaussianKernel()) if surrogate is None else surrogate
    base = GlobalSurrogateManager(surrogate)._for_driver()
    if recording or end_failures:
        return _FaultyGlobalManager(
            surrogate=base.surrogate,
            training_set=base.training_set,
            accuracy_evaluator=base.accuracy_evaluator,
            end_failures=end_failures,
        )
    return base


def _ib(
    problem: Problem,
    *,
    algorithm: Any = None,
    manager: Any = None,
    acquisition: Any = None,
    ratio: float = 0.4,
    **options: Any,
) -> _IndividualBasedStrategyComponent:
    return IndividualBasedStrategy(ratio)._for_driver(
        algorithm=_ga(problem) if algorithm is None else algorithm,
        surrogate_manager=_manager() if manager is None else manager,
        acquisition=MeanPrediction() if acquisition is None else acquisition,
        **options,
    )


def _preparation_errors(strategy: Any, problem: Problem) -> tuple[Any, ...]:
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return tuple(d for d in diagnostics if d.severity is Severity.ERROR)


def _encoder_diagnostics(strategy: Any, problem: Problem) -> tuple[Any, ...]:
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return tuple(
        d
        for d in diagnostics
        if d.code
        in {
            "feature_encoder_default_selected",
            "component_protocol_mismatch",
            "unresolved_service",
        }
        and d.path == Position.parse("strategy")
    )


@contextmanager
def _runtime(
    problem: Problem,
    strategy: Any,
    evaluator: Any = None,
    *,
    initializer: Any = None,
    termination: Any = None,
    seed: int = 11,
    **options: Any,
):
    root = Optimizer(
        strategy=strategy,
        initializer=DrivenRandom(8, 5) if initializer is None else initializer,
        termination=max_gen(2) if termination is None else termination,
    )
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    run = _runtime_configured(
        root,
        problem,
        SerialEvaluator() if evaluator is None else evaluator,
        seed=seed,
        **options,
    )
    try:
        yield run
    finally:
        run.close()


def _drive(runtime: _Runtime, limit: int = 60) -> list[StepStatus]:
    statuses = []
    for _ in range(limit):
        statuses.append(runtime.step())
        if statuses[-1] is StepStatus.FINISHED:
            return statuses
    raise AssertionError("the run did not finish")


def _ids(collection: Any) -> list[int]:
    return np.asarray(collection.get_array("id"), dtype=np.int64).tolist()


def _sources(collection: Any) -> list[int]:
    return np.asarray(
        collection.get_array(OBJECTIVE_SOURCE_COLUMN), dtype=np.uint8
    ).tolist()


def _same(left: Any, right: Any, names: tuple[str, ...]) -> None:
    assert _ids(left) == _ids(right)
    for name in names:
        a = np.asarray(left.get_array(name))
        b = np.asarray(right.get_array(name))
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        else:
            np.testing.assert_array_equal(a, b)


def _public(problem: Problem, algorithm: Any, builder: Any) -> Any:
    return (
        PublicOptimizer(problem, seed=11)
        .set_initializer(RandomInitializer(8, 5, seed=11))
        .set_algorithm(algorithm)
        .set_strategy(IndividualBasedStrategy(0.4))
        .set_surrogate_manager(GlobalSurrogateManager(RBFSurrogate(GaussianKernel())))
        .set_acquisition(MeanPrediction())
        .set_feedback_builder(builder)
        .set_evaluator(SerialEvaluator())
        .set_termination(Termination(max_gen(2)))
    )


def _fixed(monkeypatch) -> list[Any]:
    captured: list[Any] = []

    def sample(problem, rng, count):
        del problem
        captured.append(copy.deepcopy(rng.bit_generator.state))
        return _X[:count].copy()

    monkeypatch.setattr("saealib.execution.initializer._uniform_samples", sample)
    return captured


def test_ratio_component_validates_selects_and_sanitizes() -> None:
    problem = _problem()
    for ratio in (-0.25, 1.5, np.nan, np.inf, True, np.bool_(True), "0.4", None):
        with pytest.raises(ValidationError):
            RatioEvaluation(ratio)._for_driver()
    planner = RatioEvaluation(0.4, sanitize_nonfinite=True)._for_driver()
    assert (planner.ratio, planner.sanitize_nonfinite) == (0.4, True)
    with _runtime(problem, _ib(problem), termination=max_gen(0)) as run:
        assert run.step() is StepStatus.ADVANCED
        candidates = run.optimization.observation.archive.extract(np.arange(5))
    scores = AcquisitionResult(scores=np.array([1.0, np.nan, 3.0, 2.0, 0.5]))
    assert planner.plan(candidates, scores).requests[0].candidate_ids.tolist() == [
        _ids(candidates)[2],
        _ids(candidates)[3],
    ]
    with pytest.raises(ValidationError):
        RatioEvaluation(0.4)._for_driver().plan(candidates, scores)
    empty = candidates.empty_like(capacity=0)
    assert planner.plan(empty, scores).requests == ()


def test_builtin_ga_rbf_mixed_run_completes_with_counts_and_hooks() -> None:
    problem = _problem()
    manager = _manager(recording=True)
    strategy = _ib(problem, manager=manager)
    with _runtime(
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
            assert all(source == _TRUE for source in _sources(collection))
        pop = run.optimization.observation.population
        assert set(_sources(pop)) <= {_TRUE, _SURROGATE}
        for row, source in enumerate(_sources(pop)):
            if source == _TRUE:
                assert pop.get_array("f")[row, 0] == pytest.approx(
                    _sphere(pop.get_array("x")[row])[0]
                )
        assert manager.ends == [(1, 10), (2, 12), (3, 14)]


def test_local_and_constrained_composite_managers_complete() -> None:
    problem = _problem()
    manager = LocalSurrogateManager(
        RBFSurrogate(GaussianKernel()), KNNObjectiveSet(3)
    )._for_driver()
    with _runtime(
        problem, _ib(problem, manager=manager), termination=max_gen(2)
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED and run.ledger.charged == 12
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )
    constrained = _problem(constrained=True)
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
    )._for_driver()
    acquisition = CompositeAcquisition(
        {
            "objective": MeanPrediction(),
            "constraint": ProductOfFeasibility(),
            "feasibility": MeanPrediction(direction=np.array([1.0])),
        },
        combine_fn=product_combine,
    )
    with _runtime(
        constrained,
        _ib(constrained, manager=composite, acquisition=acquisition),
        termination=max_gen(2),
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
        for row, source in enumerate(_sources(obs.population)):
            if source == _TRUE:
                assert obs.population.get_array("g")[row, 0] == pytest.approx(
                    float(np.sum(obs.population.get_array("x")[row]))
                )
            else:
                assert obs.population.get_array("g")[row, 0] == 0.0
                assert obs.population.get_array("cv")[row] == 0.0


def test_pso_mixed_tells_all_and_true_only_skips_tell() -> None:
    problem = _problem()
    with _runtime(
        problem,
        _ib(problem, algorithm=PSO()._for_driver()),
        termination=max_gen(1),
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        pop = run.optimization.observation.population
        assert len(pop) == 5 and set(_sources(pop)) == {_TRUE, _SURROGATE}
        true_ids = [
            cid for cid, source in zip(_ids(pop), _sources(pop)) if source == _TRUE
        ]
        assert true_ids and len(true_ids) < 5
    manager = _manager(recording=True)
    with _runtime(
        problem,
        _ib(
            problem,
            algorithm=PSO()._for_driver(),
            manager=manager,
            feedback_builder=TrueOnlyFeedback(),
        ),
        termination=max_gen(1),
    ) as skip:
        assert skip.step() is StepStatus.ADVANCED
        initial_population = _ids(skip.optimization.observation.population)
        initial_archive = _ids(skip.optimization.observation.archive)
        assert skip.step() is StepStatus.ADVANCED
        assert _ids(skip.optimization.observation.population) == initial_population
        assert len(skip.optimization.observation.archive) > len(initial_archive)
        assert set(initial_archive) < set(_ids(skip.optimization.observation.archive))
        assert all(
            source == _TRUE
            for source in _sources(skip.optimization.observation.archive)
        )
        assert manager.ends == [(1, len(skip.optimization.observation.archive))]


def test_permutation_run_and_default_encoder_diagnostics() -> None:
    problem = _permutation_problem()
    strategy = _ib(problem, algorithm=_genome_algorithm(problem))
    diagnostic = _encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.WARNING,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    with _runtime(
        problem, strategy, initializer=GenomeInitializer(8, 5), termination=max_gen(1)
    ) as run:
        assert (
            _drive(run)[-1] is StepStatus.FINISHED
            and len(run.optimization.observation.archive) == 10
        )
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )
    for problem, severity in (
        (_problem(), Severity.INFO),
        (_sequence_problem(), Severity.WARNING),
    ):
        algorithm = (
            _ga(problem) if severity is Severity.INFO else _genome_algorithm(problem)
        )
        strategy = _ib(problem, algorithm=algorithm)
        diagnostic = _encoder_diagnostics(strategy, problem)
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
    problem = _problem()
    space_encoder, explicit = _ScaleEncoder([2.0, 2.0]), _ScaleEncoder([3.0, 3.0])
    problem.space.services.register("FeatureEncoder", space_encoder)
    log: list[np.ndarray] = []
    strategy = _ib(
        problem,
        manager=_manager(_FaultyRBF(GaussianKernel(), log=log)),
        feature_encoder=explicit,
    )
    assert strategy.feature_encoder is explicit
    assert _encoder_diagnostics(strategy, problem) == ()
    with _runtime(problem, strategy, termination=max_gen(1)) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert explicit.calls == 2 and space_encoder.calls == 0
        assert explicit.inputs[0].shape == (5, 2) and explicit.inputs[1].shape == (8, 2)
        np.testing.assert_allclose(log[0], explicit.inputs[0] * explicit.scale)
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls == 0
    service = _ib(problem)
    assert service.feature_encoder is None
    assert _encoder_diagnostics(service, problem) == ()
    with _runtime(problem, service, termination=max_gen(1)) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls > 0
    for bad_problem, bad in (
        (_problem(), object()),
        (_problem(), SimpleNamespace(encode=3)),
    ):
        assert _preparation_errors(_ib(bad_problem, feature_encoder=bad), bad_problem)
        bad_problem.space.services.register("FeatureEncoder", bad)
        assert _preparation_errors(_ib(bad_problem), bad_problem)
    valid_space = _problem()
    valid_space.space.services.register("FeatureEncoder", _ScaleEncoder([1.0, 1.0]))
    assert _preparation_errors(_ib(valid_space, feature_encoder=object()), valid_space)
    object_problem = _missing_encoder_problem()
    assert _preparation_errors(
        IndividualBasedStrategy(0.4)._for_driver(
            algorithm=_ga(_problem()),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
        ),
        object_problem,
    )
    bad_problem = _missing_encoder_problem()
    bad_problem.space.services.register("FeatureEncoder", object())
    strategy = _ib(bad_problem, algorithm=_ga(_problem()))
    assert _preparation_errors(strategy, bad_problem)
    with _runtime(problem, _ib(problem), termination=max_gen(1)) as run:
        assert run.step() is StepStatus.ADVANCED


def test_assembly_roles_fresh_defaults_and_subclass_refusal() -> None:
    problem = _problem()
    with pytest.raises(ConfigurationError, match="surrogate_manager"):
        IndividualBasedStrategy(0.4)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            acquisition=MeanPrediction(),
        )
    with pytest.raises(ConfigurationError, match="evaluation_planner"):
        _ib(problem, evaluation_planner=RatioEvaluation(0.4))
    with pytest.raises(ConfigurationError, match="evaluation_planner"):
        _ib(problem, evaluation_planner=EvaluateAll())
    with pytest.raises(ConfigurationError, match="algorithm"):
        _ib(
            problem,
            algorithm=GA(
                CrossoverBLXAlpha(prob=1.0, alpha=0.4),
                MutationUniform(prob_var=0.5),
                SequentialSelection(),
                TruncationSelection(),
            ),
        )
    with pytest.raises(ConfigurationError, match="acquisition"):
        _ib(problem, acquisition=object())
    with pytest.raises(ConfigurationError, match="feedback"):
        _ib(problem, feedback_builder=object())

    class DerivedStrategy(IndividualBasedStrategy):
        pass

    class DerivedPlanner(RatioEvaluation):
        pass

    with pytest.raises(ConfigurationError, match="_for_driver"):
        DerivedStrategy(0.4)._for_driver(
            algorithm=_ga(problem),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
        )
    with pytest.raises(ConfigurationError, match="_for_driver"):
        DerivedPlanner(0.4)._for_driver()
    first, second = _ib(problem), _ib(problem)
    assert first.evaluation_planner is not second.evaluation_planner
    assert first.evaluation_planner.ratio == 0.4
    assert first.evaluation_planner.sanitize_nonfinite is True
    assert first.feedback_builder is not second.feedback_builder
    planner, builder = EvaluateAll()._for_driver(), _RecordingFeedback()
    kept = _ib(problem, evaluation_planner=planner, feedback_builder=builder)
    assert kept.evaluation_planner is planner and kept.feedback_builder is builder
    assert first.acquisition is not second.acquisition
    assert not hasattr(first, "contract")


def test_acquisition_direction_reads_bound_problem_and_respects_existing_settings() -> (
    None
):
    problem = _problem()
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
    )._for_driver()
    strategy = _ib(problem, acquisition=composite, manager=manager)
    assert strategy.acquisition is composite
    assert (
        mean.direction is None
        and child_a.direction is None
        and child_b.direction is None
    )
    assert strategy.acquisition.acquisitions["a"] is child_a
    assert strategy.acquisition.acquisitions["b"] is child_b
    with _runtime(problem, strategy, termination=max_gen(1), seed=13) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        for name in ("a", "b"):
            assert (
                strategy.acquisition.acquisitions[name].direction.tolist()
                == problem.direction.tolist()
            )
    directed = _ib(problem, acquisition=mean)
    assert directed.acquisition is mean and mean.direction is None
    with _runtime(problem, directed, termination=max_gen(1), seed=13) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert mean.direction.tolist() == problem.direction.tolist()
    kept_strategy = _ib(problem, acquisition=kept)
    assert kept_strategy.acquisition is kept
    with _runtime(problem, kept_strategy, termination=max_gen(1), seed=13) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert kept.direction.tolist() == [1.0]
    assert _ib(problem, acquisition=insensitive).acquisition is insensitive


def test_driven_pso_matches_public_run_with_fixed_inputs(monkeypatch) -> None:
    problem = _problem()
    captured = _fixed(monkeypatch)
    public_state = _public(problem, PSO(), MixedFeedback()).run()
    initializer = FixedRows(_X.tolist())
    initializer.n_init_population = 5
    with _runtime(
        problem,
        _ib(problem, algorithm=PSO()._for_driver()),
        initializer=initializer,
        termination=max_gen(2),
        seed=11,
    ) as run:
        run.streams.stream(
            Position.parse("strategy.algorithm")
        ).bit_generator.state = captured[0]
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (
            public_state.gen,
            public_state.fe,
            public_state.decision_count,
        )
        pso_columns = (
            "x",
            "f",
            "g",
            "cv",
            "objective_source",
            "velocity",
            "pbest_x",
            "pbest_f",
            "pbest_cv",
        )
        _same(obs.population, public_state.population, pso_columns)
        for name in ("archive", "pareto_archive"):
            _same(
                getattr(obs, name),
                getattr(public_state, name),
                ("x", "f", "g", "cv", "objective_source"),
            )


@pytest.mark.parametrize("mixed", [False, True])
def test_driven_ga_matches_public_run_up_to_tell(monkeypatch, mixed: bool) -> None:
    problem = _problem()
    evaluator_public = ScriptedEvaluator()
    _fixed(monkeypatch)
    public_builder = MixedFeedback() if mixed else TrueOnlyFeedback()
    generations = 1 if mixed else 2
    public = _public(
        problem,
        GA(
            _MeanCrossover(),
            _ShiftMutation(),
            SequentialSelection(),
            TruncationSelection(),
        ),
        public_builder,
    )
    public.set_termination(Termination(max_gen(generations)))
    public.set_evaluator(evaluator_public)
    public_state = public.run()
    evaluator_driven = ScriptedEvaluator()
    feedback = _RecordingFeedback() if mixed else TrueOnlyFeedback()
    strategy = _ib(
        problem, algorithm=_ga(problem, deterministic=True), feedback_builder=feedback
    )
    initializer = FixedRows(_X.tolist())
    initializer.n_init_population = 5
    with _runtime(
        problem,
        strategy,
        evaluator_driven,
        initializer=initializer,
        termination=max_gen(generations),
        seed=11,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert [r.candidate_ids.tolist() for r in evaluator_public.submitted] == [
            r.candidate_ids.tolist() for r in evaluator_driven.submitted[1:]
        ]
        for name in ("archive", "pareto_archive"):
            _same(
                getattr(obs, name),
                getattr(public_state, name),
                ("x", "f", "g", "cv", "objective_source"),
            )
        if not mixed:
            columns = ("x", "f", "g", "cv", "objective_source")
            _same(obs.population, public_state.population, columns)
        else:
            assert len(feedback.calls) == 1 and len(feedback.calls[0][0]) == 5
            assert set(feedback.calls[0][1]) < set(feedback.calls[0][0])
            assert _sources(public_state.population) == [_TRUE] * len(
                public_state.population
            )
            assert _SURROGATE in _sources(obs.population)
        assert (obs.gen, obs.fe) == (public_state.gen, public_state.fe)


def test_surrogate_predict_receives_population_and_progress() -> None:
    problem = _problem()
    seen: list[tuple[int, int]] = []
    surrogate = _FaultyRBF(GaussianKernel(), progress_log=seen)
    manager = GlobalSurrogateManager(
        surrogate, TopKBipartitionSet(source="population", top_ratio=0.5)
    )._for_driver()
    with _runtime(
        problem, _ib(problem, manager=manager), termination=max_gen(2), seed=91
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
    assert seen == [(0, 0), (1, 1)]


def test_split_reversed_and_streaming_partial_match_sync() -> None:
    for kind in ("ga", "pso"):
        observations = []
        for mode in ("sync", "reversed", "partial"):
            problem = _problem()
            algorithm = _ga(problem) if kind == "ga" else PSO()._for_driver()
            evaluator = {
                "sync": SerialEvaluator(),
                "reversed": ReversedDelivery(),
                "partial": _PartialEvaluator(),
            }[mode]
            with _runtime(
                problem,
                _ib(problem, algorithm=algorithm),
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
                observations.append(run.optimization.observation)
        for other in observations[1:]:
            for name in ("population", "archive"):
                _same(
                    getattr(observations[0], name),
                    getattr(other, name),
                    ("x", "f", "g", "cv", "objective_source", "id"),
                )


@pytest.mark.parametrize("kind", ["ga", "pso"])
def test_failed_true_rows_fall_back_to_predictions_by_id(kind: str) -> None:
    for mode in ("partial", "full"):
        problem = _problem()
        algorithm = _ga(problem) if kind == "ga" else PSO()._for_driver()
        evaluator = ScriptedEvaluator()
        evaluator.script[2] = (
            [("partial", 1), ("fail", 0)] if mode == "partial" else [("fail", 0)]
        )
        feedback = _RecordingFeedback()
        predictions: list[np.ndarray] = []
        surrogate = _FaultyRBF(GaussianKernel(), outputs=predictions)
        with _runtime(
            problem,
            _ib(
                problem,
                algorithm=algorithm,
                manager=_manager(surrogate),
                feedback_builder=feedback,
            ),
            evaluator,
            termination=max_gen(1),
            seed=29,
            on_failure="skip",
        ) as run:
            assert _drive(run)[-1] is StepStatus.FINISHED
            obs = run.optimization.observation
            assert len(obs.archive) == (9 if mode == "partial" else 8)
            assert len(feedback.calls) == 1
            ids, evaluated = feedback.calls[0]
            sources, values = feedback.sources[0], feedback.values[0]
            pred_by_id = dict(zip(ids, predictions[0][:, 0], strict=True))
            if mode == "partial":
                assert len(evaluated) == 1
                assert sources.count(_TRUE) == 1 and sources.count(_SURROGATE) == 4
                assert all(source == _TRUE for source in _sources(obs.archive))
            else:
                assert evaluated == [] and sources == [_SURROGATE] * 5
            for cid, source, value in zip(ids, sources, values, strict=True):
                if source == _SURROGATE:
                    assert value == pytest.approx(pred_by_id[cid], nan_ok=True)


def test_nan_worst_fallback_and_pairwise_predictions() -> None:
    problem = _problem()
    feedback = _RecordingFeedback()
    with _runtime(
        problem,
        _ib(problem, manager=_manager(_NaNRegression()), feedback_builder=feedback),
        termination=max_gen(1),
        seed=31,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert _IMPUTED in feedback.sources[0]
        assert np.isfinite(run.optimization.observation.archive.get_array("f")).all()
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )
    with _runtime(
        problem,
        _ib(
            problem,
            algorithm=PSO()._for_driver(),
            manager=_manager(_NaNRegression()),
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
            row for row, source in enumerate(_sources(pop)) if source == _IMPUTED
        ]
        assert imputed
        for row in imputed:
            assert pop.get_array("f")[row, 0] == pytest.approx(worst)
    pairwise = PairwiseSurrogateManager(RecordingComparison())._for_driver()
    feedback = _RecordingFeedback()
    with _runtime(
        problem,
        _ib(
            problem,
            manager=pairwise,
            acquisition=WinRateAcquisition(),
            feedback_builder=feedback,
        ),
        termination=max_gen(1),
        seed=31,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert _SURROGATE in feedback.sources[0]
        assert np.isnan(feedback.values[0][feedback.sources[0].index(_SURROGATE)])
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )


@pytest.mark.parametrize("kind", ["ga", "pso"])
def test_default_ratio_planner_caps_true_evaluations_to_remaining_budget(
    kind: str,
) -> None:
    problem = _problem()
    feedback = _RecordingFeedback()
    algorithm = _ga(problem) if kind == "ga" else PSO()._for_driver()
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _ib(problem, algorithm=algorithm, feedback_builder=feedback),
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
    problem = _problem()
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _ib(problem, evaluation_planner=_ContractPlanner(build)),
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
    problem = _problem()
    with _runtime(
        problem,
        _ib(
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


def test_feedback_outside_proposal_and_non_final_delivery() -> None:
    problem = _problem()
    with _runtime(
        problem,
        _ib(problem, feedback_builder=_UnknownCandidateFeedback()),
        termination=max_gen(2),
        seed=47,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="did not evaluate"):
            run.step()
        assert run.optimization.decision_count == 0
    algorithm, manager = _ga(problem, cls=_RecordingGA), _manager(recording=True)
    strategy = _ib(problem, algorithm=algorithm, manager=manager)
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


def test_empty_population_empty_candidates_and_empty_plan_counts() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    algorithm = _ga(problem, cls=_RecordingGA)
    with _runtime(
        problem,
        _ib(problem, algorithm=algorithm),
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
        _ib(problem, algorithm=_ga(problem, cls=_EmptyGA), manager=manager),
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
        _ib(
            problem,
            algorithm=_ga(problem, cls=_RecordingGA),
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
    problem = _problem()
    for stage in ("predict", "post_fit", "tell", "on_generation_end"):
        algorithm, surrogate = (
            _ga(problem, cls=_RecordingGA),
            _FaultyRBF(GaussianKernel()),
        )
        manager = _manager(surrogate)
        if stage == "predict":
            surrogate.predict_failures = [1]
        elif stage == "post_fit":
            surrogate.post_fit_failures = [1]
        elif stage == "tell":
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
            _ib(problem, algorithm=algorithm, manager=manager),
            evaluator,
            termination=max_gen(3),
            seed=59,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            charged, submitted, population = (
                run.ledger.charged,
                len(evaluator.submitted),
                _ids(run.optimization.observation.population),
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
            assert _ids(run.optimization.observation.population) == population
            assert surrogate.post_fit_count == 0 and surrogate.n_features_in_ is None
            assert run.step() is StepStatus.ADVANCED
            assert (
                run.ledger.charged == 10 and len(evaluator.submitted) == submitted + 1
            )
            assert surrogate.post_fit_count == 1 and surrogate.n_features_in_ == 2


def test_parameter_updates_fixed_attributes_and_replacements() -> None:
    problem = _problem()
    target = RBFSurrogate(GaussianKernel(), alpha=1e-6)
    strategy = _ib(problem, manager=_manager(target))
    with _runtime(problem, strategy, termination=max_gen(10), seed=61) as run:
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
                EvaluateAll()._for_driver(),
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
        replacement_algorithm = _ga(problem, cls=_RecordingGA)
        replacement_manager = _manager(recording=True)
        replacement_acquisition = MeanPrediction(direction=problem.direction)
        replacement_feedback = _RecordingFeedback()
        for old, new in (
            (strategy.algorithm, replacement_algorithm),
            (strategy.surrogate_manager, replacement_manager),
            (strategy.acquisition, replacement_acquisition),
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
            and strategy.feedback_builder is replacement_feedback
        )
        assert (
            len(replacement_algorithm.tells) == 1
            and len(replacement_feedback.calls) == 1
            and replacement_manager.ends
        )
        replacement_strategy = _ib(problem)
        run.request(
            ReplaceComponent(run.tree.position_of(strategy), replacement_strategy)
        )
        assert (
            run.step() is StepStatus.ADVANCED
            and run.optimization.root.strategy is replacement_strategy
        )
    for ratio in (-0.25, 1.5, np.nan, np.inf, True, np.bool_(True), "0.4", None):
        with pytest.raises(ValidationError):
            _ib(problem, ratio=ratio)
        with pytest.raises(ValidationError):
            _ib(
                problem,
                ratio=ratio,
                evaluation_planner=EvaluateAll()._for_driver(),
            )
    rejected = _ib(problem)
    with _runtime(problem, rejected, termination=max_gen(2), seed=63) as run:
        assert run.step() is StepStatus.ADVANCED
        position = run.tree.position_of(rejected)
        with pytest.raises(ReplacementRejectedError) as raised:
            run.request(SetParameter(position, "evaluation_ratio", 1.5))
            run.step()
        assert raised.value.recoverable is False and run.fatal is True
        assert raised.value.diagnostics[0].code == "parameter_change_refused"
        assert rejected.evaluation_ratio == 0.4


def test_pso_parameter_and_runtime_acquisition_replacement() -> None:
    problem = _problem()
    algorithm = PSO()._for_driver()
    with _runtime(
        problem, _ib(problem, algorithm=algorithm), termination=max_gen(3), seed=73
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        run.request(SetParameter(run.tree.position_of(algorithm), "w", 0.5))
        assert run.step() is StepStatus.ADVANCED and algorithm.w == 0.5
    max_problem = _max_problem()
    observations = []
    for replace in (False, True):
        strategy = _ib(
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


def test_maximization_lcb_direction_reads_bound_problem_without_copy() -> None:
    problem = _max_problem()
    lcb = LowerConfidenceBound()
    strategy = _ib(problem, acquisition=lcb)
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
    strategy = _ib(
        problem,
        manager=_manager(SklearnGPRSurrogate()),
        acquisition=lcb,
    )
    with _runtime(problem, strategy, termination=max_gen(1), seed=79) as run:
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
    )._for_driver()
    copied = _ib(problem, acquisition=composite, manager=manager)
    assert copied.acquisition is composite
    assert composite.acquisitions == original
    assert composite.acquisitions["a"] is child_a
    assert composite.acquisitions["b"] is child_b
    assert getattr(child_a, "direction", None) is None
    assert getattr(child_b, "direction", None) is None
    with _runtime(problem, copied, termination=max_gen(1), seed=79) as run:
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
    assert _ib(problem, acquisition=unchanged).acquisition is unchanged


def test_acquisition_prepare_receives_progress_with_beta_schedule() -> None:
    problem = _problem()
    acquisition = LowerConfidenceBound(beta_schedule=gp_ucb_beta_schedule(100))
    strategy = _ib(
        problem, manager=_manager(SklearnGPRSurrogate()), acquisition=acquisition
    )
    with _runtime(problem, strategy, termination=max_gen(1), seed=89) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert len(run.optimization.observation.archive) == 10
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )


def test_propose_and_apply_results_require_a_comparator_and_full_swarm() -> None:
    problem = _problem()
    strategy = _ib(problem)
    progress = Progress(step=1, fe=8, decision_count=0, gen=0)
    with pytest.raises(ConfigurationError, match="comparator"):
        strategy.propose(None, None, progress=progress, limit=None, comparator=None)
    results = ProposalResults(
        candidates=None,
        predictions=None,
        plan_state=None,
        evaluated=None,
        arrived=None,
        final=True,
    )
    with pytest.raises(ConfigurationError, match="comparator"):
        strategy.apply_results(results, None, None, progress=progress, comparator=None)
    with _runtime(
        problem,
        _ib(problem, algorithm=_short_pso(problem)),
        termination=max_gen(2),
        seed=97,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="one candidate per row"):
            run.step()
        assert run.ledger.charged == 8 and run.optimization.decision_count == 0


def test_waiting_step_applies_queued_changes_after_the_open_plan() -> None:
    problem = _problem()
    evaluator = _HeldEvaluator()
    strategy = _ib(problem)
    with _runtime(
        problem, strategy, evaluator, termination=max_gen(4), seed=101
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        old_manager = strategy.surrogate_manager
        replacement_manager = _manager(recording=True)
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
        assert strategy.surrogate_manager is replacement_manager
        assert len(evaluator.submitted) == 3
        assert len(evaluator.submitted[-1].candidate_ids) == 4
        assert replacement_manager.ends and replacement_manager.ends[0][0] == 2


def test_empty_feedback_still_calls_on_generation_end() -> None:
    problem = _problem()
    algorithm = _ga(problem, cls=_RecordingGA)
    manager = _manager(recording=True)
    with _runtime(
        problem,
        _ib(
            problem,
            algorithm=algorithm,
            manager=manager,
            feedback_builder=NoFeedback(),
        ),
        termination=max_gen(1),
        seed=103,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        population = _ids(run.optimization.observation.population)
        assert run.step() is StepStatus.ADVANCED
        assert algorithm.tells == []
        assert _ids(run.optimization.observation.population) == population
        assert len(run.optimization.observation.archive) == 10
        assert manager.ends == [(1, 10)]


def test_explicit_ratio_planner_ignores_ratio_update_and_budget_limit() -> None:
    problem = _problem()
    explicit = RatioEvaluation(0.4)._for_driver()
    strategy = _ib(problem, evaluation_planner=explicit)
    with _runtime(problem, strategy, termination=max_gen(4), seed=107) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 10
        run.request(
            SetParameter(run.tree.position_of(strategy), "evaluation_ratio", 0.8)
        )
        assert run.step() is StepStatus.ADVANCED and run.ledger.charged == 12
    evaluator = ScriptedEvaluator()
    budgeted = _ib(problem, evaluation_planner=explicit)
    with _runtime(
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
    with _runtime(
        problem, _ib(problem, ratio=0.0), termination=max_gen(1), seed=113
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 9

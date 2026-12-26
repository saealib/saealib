"""Labels, ranks, and constraint values are never read as objective values."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any, ClassVar

import numpy as np
import pytest
from _support.component_fakes import RecordingComparison, archive_from_rows
from _support.problems import optional_constraint_sphere_problem
from _support.surrogate_fixtures import acquisition_call_arguments

from saealib import (
    GA,
    PSO,
    DirectStrategy,
    EvaluationPlan,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    InequalityConstraint,
    Optimizer,
    PreSelectionStrategy,
    Problem,
    RandomInitializer,
    RBFSurrogate,
    ReplaceComponent,
    ReplacementRejectedError,
    SetParameter,
    SklearnGPRSurrogate,
    max_fe,
    max_gen,
    max_steps,
)
from saealib.acquisition import (
    AcquisitionFunction,
    AcquisitionResult,
    BatchExpectedImprovement,
    CompositeAcquisition,
    CORSDistance,
    EHVIAcquisition,
    ExpectedImprovement,
    LowerConfidenceBound,
    MaxUncertainty,
    MeanPrediction,
    ParEGOAcquisition,
    PointwiseAcquisition,
    ProbabilityOfFeasibility,
    ProductOfFeasibility,
    SMSEGOAcquisition,
    WinRateAcquisition,
)
from saealib.exceptions import ConfigurationError
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    TRUE,
    ComparatorWorstFallback,
    MixedFeedback,
    NoFeedback,
    PredictedFeedback,
    TrueOnlyFeedback,
)
from saealib.planning import (
    EvaluateAll,
    EvaluationPlanner,
    RatioEvaluation,
    TopKEvaluation,
)
from saealib.surrogate import (
    ArchiveObjectiveSet,
    ComparisonSurrogate,
    CompositeSurrogateManager,
    ConstraintObjectiveSet,
    FeasibilityClassificationSet,
    GaussianKernel,
    GlobalSurrogateManager,
    KNNConstraintObjectiveSet,
    KNNObjectiveSet,
    LevelBasedSet,
    LocalSurrogateManager,
    PairwiseComparisonSet,
    PairwiseSurrogateManager,
    PredictionChannel,
    ReferencePointComparisonSet,
    Surrogate,
    SurrogatePrediction,
    TopKBipartitionSet,
    TrainingData,
    TrainingSet,
    product_combine,
)

DIM = 3
TARGET = np.array([-1.3, 0.4, 1.7])
TRUE_CODE = OBJECTIVE_SOURCE_CODES[TRUE]


def _distance(x: Any) -> np.ndarray:
    return ((np.atleast_2d(np.asarray(x, dtype=float)) - TARGET) ** 2).sum(axis=1)


class _RankOracle(Surrogate):
    """Predict the target of the next worse training row, judged by the true value."""

    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        order = np.argsort(_distance(train_x), kind="stable")
        self.known = _distance(train_x)[order]
        self.targets = np.asarray(train_y, dtype=float).reshape(len(train_x), -1)[order]

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        rows = np.searchsorted(self.known, _distance(test_x))
        rows = np.minimum(rows, len(self.known) - 1)
        x = np.atleast_2d(np.asarray(test_x, dtype=float))
        return SurrogatePrediction.objective(self.targets[rows], x=x)


class _WinnerOracle(ComparisonSurrogate):
    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        left, right = np.split(np.asarray(train_x), 2, axis=1)
        assert np.array_equal(train_y == 1.0, _distance(left) <= _distance(right))

    def predict_proba(self, test_x: np.ndarray) -> SurrogatePrediction:
        left, right = np.split(np.asarray(test_x), 2, axis=1)
        wins = _distance(left) <= _distance(right)
        return SurrogatePrediction.objective(wins.astype(float)[:, None])


class _WorstRowsAreZero(TrainingSet):
    target_kind = "score"

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        assert comparator is not None
        order = comparator.sort_population(archive)
        labels = (np.arange(len(order)) < len(order) // 4).astype(float)
        return TrainingData(archive.get_array("x")[order], labels)


class _OracleClassifier(_RankOracle, ComparisonSurrogate):
    def predict_proba(self, test_x: np.ndarray) -> SurrogatePrediction:
        return _RankOracle.predict(self, test_x)


LABEL_MANAGERS = {
    "top_k": lambda: GlobalSurrogateManager(_RankOracle(), TopKBipartitionSet()),
    "level": lambda: GlobalSurrogateManager(
        _RankOracle(), LevelBasedSet(source="archive", n_levels=5)
    ),
    "reference": lambda: GlobalSurrogateManager(
        _RankOracle(), ReferencePointComparisonSet("archive_best")
    ),
    "local_level": lambda: LocalSurrogateManager(
        _RankOracle(), LevelBasedSet(source="archive", n_levels=5)
    ),
    "pairwise": lambda: PairwiseSurrogateManager(_WinnerOracle()),
    "classifier": lambda: GlobalSurrogateManager(
        _OracleClassifier(), _WorstRowsAreZero()
    ),
    "composite": lambda: CompositeSurrogateManager(
        {"objective": GlobalSurrogateManager(_RankOracle(), TopKBipartitionSet())}
    ),
}
STRATEGIES = {
    "ib": lambda **kw: IndividualBasedStrategy(0.2, **kw),
    "ps": lambda **kw: PreSelectionStrategy(12, 2, **kw),
}


def _problem(
    sign: float, constrained: bool, requested: list, hard_max_fe: int | None = None
) -> Problem:
    def func(x: Any) -> float:
        requested.append(np.array(x, dtype=float))
        return sign * float(_distance(x)[0])

    # Only a small ball around the optimum is feasible.
    constraints = (
        [InequalityConstraint(lambda x: float(_distance(x)[0]) - 0.5)]
        if constrained
        else None
    )
    return Problem(
        func,
        dim=DIM,
        n_obj=1,
        direction=np.array([-sign]),
        lb=[-4.0] * DIM,
        ub=[4.0] * DIM,
        constraints=constraints,
        hard_max_fe=hard_max_fe,
    )


def _run(checked_runtime, strategy, *, sign=1.0, constrained=False, budget=30, seed=3):
    """Return the requested points, the final population, and its true values."""
    requested: list[np.ndarray] = []
    problem = _problem(sign, constrained, requested)
    root = Optimizer(
        problem,
        strategy=strategy,
        initializer=RandomInitializer(12, 8),
        termination=max_fe(budget),
    )
    with checked_runtime(root, seed=seed) as runtime:
        runtime.run()
        population = runtime.optimizer.observation.population
        columns = {
            name: np.array(population.get_array(name))
            for name in ("x", "f", "g", "cv", "objective_source")
        }
    return np.array(requested), columns


def _assert_guided(points: np.ndarray) -> None:
    """Assert that the points chosen by the labels are close to the optimum."""
    initial, chosen = _distance(points[:12]), _distance(points[12:])
    assert np.median(chosen) < 0.5 * np.median(initial)


@pytest.mark.parametrize("constrained", (False, True), ids=("free", "constrained"))
@pytest.mark.parametrize("strategy", tuple(STRATEGIES))
@pytest.mark.parametrize("kind", tuple(LABEL_MANAGERS))
def test_labels_guide_both_directions_and_never_enter_the_population(
    checked_runtime: Any, kind: str, strategy: str, constrained: bool
) -> None:
    acquisition = {
        "pairwise": WinRateAcquisition,
        "composite": lambda: CompositeAcquisition(
            {"objective": MeanPrediction()}, product_combine
        ),
    }.get(kind, MeanPrediction)
    requested = []
    for sign in (1.0, -1.0):
        points, population = _run(
            checked_runtime,
            STRATEGIES[strategy](
                surrogate_manager=LABEL_MANAGERS[kind](), acquisition=acquisition()
            ),
            sign=sign,
            constrained=constrained,
        )
        requested.append(points)
        assert (population["objective_source"] == TRUE_CODE).all()
        np.testing.assert_array_equal(
            population["f"][:, 0], sign * _distance(population["x"])
        )
    np.testing.assert_array_equal(requested[0], requested[1])
    _assert_guided(requested[0])


@pytest.mark.parametrize("training_set", (ConstraintObjectiveSet, lambda: None))
def test_constraint_values_never_enter_the_population(
    checked_runtime: Any, training_set: Any
) -> None:
    chosen = training_set() or KNNConstraintObjectiveSet(6)
    manager_type = (
        LocalSurrogateManager
        if isinstance(chosen, KNNConstraintObjectiveSet)
        else GlobalSurrogateManager
    )
    _, population = _run(
        checked_runtime,
        IndividualBasedStrategy(
            0.2,
            surrogate_manager=manager_type(SklearnGPRSurrogate(), chosen),
            acquisition=ProbabilityOfFeasibility(),
        ),
        constrained=True,
    )
    np.testing.assert_array_equal(population["f"][:, 0], _distance(population["x"]))


class _RecordingGA(GA):
    """Record what each generation feeds back."""

    def tell(self, population, offspring, feedback, *, comparator):
        self.told = [*getattr(self, "told", []), feedback]
        super().tell(population, offspring, feedback, comparator=comparator)


class _RecordingPSO(PSO):
    def tell(self, population, offspring, feedback, *, comparator):
        self.told = [*getattr(self, "told", []), feedback]
        super().tell(population, offspring, feedback, comparator=comparator)


class _EvaluateNothing(EvaluationPlanner):
    def plan(self, candidates, acquisition):
        return EvaluationPlan()


class _KeepFeedback(MixedFeedback):
    """Record the channels a feedback builder can read."""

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
        self.channels = [*getattr(self, "channels", []), set(prediction.channels)]
        return super().build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )


def _told(checked_runtime, algorithm, planner=None, *, manager="top_k", feedback=None):
    strategy = IndividualBasedStrategy(
        0.25,
        algorithm=algorithm,
        surrogate_manager=(
            GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))
            if manager == "objective"
            else LABEL_MANAGERS[manager]()
        ),
        acquisition=WinRateAcquisition() if manager == "pairwise" else None,
        evaluation_planner=planner,
        feedback_builder=feedback,
    )
    root = Optimizer(
        _problem(1.0, False, []),
        strategy=strategy,
        initializer=RandomInitializer(12, 8),
        termination=max_steps(3),
    )
    with checked_runtime(root, seed=5) as runtime:
        runtime.run()
        strategy = runtime.optimizer.strategy
        return getattr(strategy.algorithm, "told", []), strategy.feedback_builder


def _recording_ga() -> _RecordingGA:
    from saealib import (
        CrossoverBLXAlpha,
        MutationUniform,
        SequentialSelection,
        TruncationSelection,
    )

    return _RecordingGA(
        crossover=CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        mutation=MutationUniform(prob_var=0.3),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


@pytest.mark.parametrize("manager", ("top_k", "pairwise"))
def test_only_evaluated_rows_reach_the_algorithm(
    checked_runtime: Any, manager: str
) -> None:
    told, _ = _told(checked_runtime, _recording_ga(), manager=manager)
    assert told
    for feedback in told:
        assert len(feedback.candidate_ids) == 2
        assert feedback.evaluated_mask.all()
        assert np.isfinite(feedback.f).all()


def test_every_row_reaches_the_algorithm_when_all_are_evaluated(
    checked_runtime: Any,
) -> None:
    told, _ = _told(checked_runtime, _recording_ga(), EvaluateAll())
    assert told
    assert all(len(feedback.candidate_ids) == 8 for feedback in told)


def test_nothing_reaches_the_algorithm_when_nothing_is_evaluated(
    checked_runtime: Any,
) -> None:
    told, _ = _told(checked_runtime, _recording_ga(), _EvaluateNothing())
    assert told == []


def test_objective_predictions_still_fill_the_unevaluated_rows(
    checked_runtime: Any,
) -> None:
    told, _ = _told(checked_runtime, _recording_ga(), manager="objective")
    assert told
    for feedback in told:
        assert len(feedback.candidate_ids) == 8
        assert feedback.evaluated_mask.sum() == 2
        assert np.isfinite(feedback.f).all()


def test_a_swarm_receives_a_row_for_every_particle(checked_runtime: Any) -> None:
    told, _ = _told(checked_runtime, _RecordingPSO())
    assert told
    for feedback in told:
        assert len(feedback.candidate_ids) == 8
        assert np.isnan(feedback.f[~feedback.evaluated_mask]).all()


def test_an_explicit_fallback_value_keeps_the_unevaluated_rows(
    checked_runtime: Any,
) -> None:
    told, _ = _told(
        checked_runtime, _recording_ga(), feedback=ComparatorWorstFallback()
    )
    assert told
    assert all(len(feedback.candidate_ids) == 8 for feedback in told)


@pytest.mark.parametrize(
    "manager, seen", [("top_k", set()), ("objective", {"objective"})]
)
def test_a_feedback_builder_sees_the_objective_channel_only_for_objectives(
    checked_runtime: Any, manager: str, seen: set
) -> None:
    _, builder = _told(
        checked_runtime, _recording_ga(), manager=manager, feedback=_KeepFeedback()
    )
    assert builder.channels
    assert all(channels == seen for channels in builder.channels)


# ---------------------------------------------------------------------------
# Refused configurations
# ---------------------------------------------------------------------------


def _constrained_two_objectives(n_obj: int = 1) -> Problem:
    return Problem(
        lambda x: np.array([np.sum(x**2), np.sum((x - 1.0) ** 2)])[:n_obj],
        dim=2,
        n_obj=n_obj,
        direction=-np.ones(n_obj),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(x[0]) - 1.0)],
    )


def _gpr(training_set: Any) -> GlobalSurrogateManager:
    return GlobalSurrogateManager(SklearnGPRSurrogate(), training_set)


def _nest(acquisition: Any, name: str = "objective", depth: int = 2) -> Any:
    for level in range(depth):
        acquisition = CompositeAcquisition(
            {name if level == depth - 1 else "objective": acquisition}, product_combine
        )
    return acquisition


def _pairwise() -> PairwiseSurrogateManager:
    return PairwiseSurrogateManager(RecordingComparison())


def _optimizer(strategy: Any, n_obj: int = 1, **options: Any) -> Optimizer:
    options.setdefault("termination", max_gen(2))
    return Optimizer(
        _constrained_two_objectives(n_obj),
        strategy=strategy,
        initializer=RandomInitializer(8, 6),
        **options,
    )


ADVICE = {
    "labels": "MeanPrediction",
    "pairs": "MeanPrediction",
    "nested": "MeanPrediction",
    "constraints": "SklearnGPRSurrogate, and ProbabilityOfFeasibility",
    "win_rate": "WinRateAcquisition",
    "no_objective_channel": "a manager named 'objective'",
}


def _assert_refused(
    optimizer: Optimizer, reader: str, kind: str = "constraints"
) -> None:
    with pytest.raises(ConfigurationError, match=reader) as refusal:
        optimizer.create_runtime(seed=0)
    diagnostics = [
        item
        for item in refusal.value.diagnostics
        if item.code == "prediction_kind_mismatch"
    ]
    assert diagnostics
    for item in diagnostics:
        assert ADVICE[kind] in item.message


OTHER_VALUES = {
    "labels": lambda: _gpr(TopKBipartitionSet()),
    "constraints": lambda: _gpr(ConstraintObjectiveSet()),
    "pairs": lambda: _gpr(PairwiseComparisonSet()),
    "nested": lambda: CompositeSurrogateManager(
        {
            "objective": CompositeSurrogateManager(
                {"objective": _gpr(LevelBasedSet(source="archive"))}
            )
        }
    ),
    "win_rate": _pairwise,
    "no_objective_channel": lambda: CompositeSurrogateManager(
        {"other": _gpr(ArchiveObjectiveSet())}
    ),
}


def _reader_of(kind: str) -> Any:
    if kind == "win_rate":
        return WinRateAcquisition()
    if kind == "no_objective_channel":
        return CompositeAcquisition({"other": MeanPrediction()}, product_combine)
    if kind == "nested":
        return CompositeAcquisition({"objective": MeanPrediction()}, product_combine)
    return MeanPrediction()


@pytest.mark.parametrize("kind", tuple(OTHER_VALUES))
def test_surrogate_generations_need_objective_predictions(kind: str) -> None:
    _assert_refused(
        _optimizer(
            GenerationBasedStrategy(
                2,
                surrogate_manager=OTHER_VALUES[kind](),
                acquisition=_reader_of(kind),
            )
        ),
        "GenerationBasedStrategy with gen_ctrl > 0",
        kind,
    )


@pytest.mark.parametrize("strategy", ("ib", "ps", "gb"))
@pytest.mark.parametrize("kind", tuple(OTHER_VALUES))
def test_predicted_feedback_needs_objective_predictions(
    kind: str, strategy: str
) -> None:
    build = {**STRATEGIES, "gb": lambda **kw: GenerationBasedStrategy(0, **kw)}
    _assert_refused(
        _optimizer(
            build[strategy](
                surrogate_manager=OTHER_VALUES[kind](),
                acquisition=_reader_of(kind),
                feedback_builder=ComparatorWorstFallback(PredictedFeedback())
                if strategy == "ib"
                else PredictedFeedback(),
            )
        ),
        "feeds predicted objective values back",
        kind,
    )


@pytest.mark.parametrize("kind", ("labels", "constraints", "pairs"))
@pytest.mark.parametrize(
    "acquisition, n_obj",
    [
        (ExpectedImprovement, 1),
        (BatchExpectedImprovement, 1),
        (ParEGOAcquisition, 2),
        (EHVIAcquisition, 2),
        (SMSEGOAcquisition, 2),
    ],
)
def test_acquisitions_with_an_archive_incumbent_need_objective_predictions(
    acquisition: Any, n_obj: int, kind: str
) -> None:
    strategy = PreSelectionStrategy(
        6, 2, surrogate_manager=OTHER_VALUES[kind](), acquisition=acquisition()
    )
    _assert_refused(_optimizer(strategy, n_obj), acquisition.__name__, kind)


@pytest.mark.parametrize("strategy", tuple(STRATEGIES))
@pytest.mark.parametrize("sign", (1.0, -1.0), ids=("min", "max"))
def test_the_advised_pair_for_constraint_values_prefers_small_violations(
    checked_runtime: Any, strategy: str, sign: float
) -> None:
    points, population = _run(
        checked_runtime,
        STRATEGIES[strategy](
            surrogate_manager=GlobalSurrogateManager(
                SklearnGPRSurrogate(normalize_y=True), ConstraintObjectiveSet()
            ),
            acquisition=ProbabilityOfFeasibility(),
        ),
        sign=sign,
        constrained=True,
    )
    _assert_guided(points)
    np.testing.assert_array_equal(
        population["f"][:, 0], sign * _distance(population["x"])
    )


def test_the_advised_objective_manager_makes_a_composite_work() -> None:
    manager = CompositeSurrogateManager(
        {"objective": _gpr(ArchiveObjectiveSet()), "other": _gpr(TopKBipartitionSet())}
    )
    acquisition = CompositeAcquisition(
        {"objective": MeanPrediction(), "other": MeanPrediction()}, product_combine
    )
    with _optimizer(
        GenerationBasedStrategy(2, surrogate_manager=manager, acquisition=acquisition)
    ).create_runtime(seed=0) as runtime:
        runtime.run()


def test_an_incumbent_acquisition_is_checked_per_channel() -> None:
    def build(objective: Any, feasibility: Any) -> Optimizer:
        return _optimizer(
            PreSelectionStrategy(
                6,
                2,
                surrogate_manager=CompositeSurrogateManager(
                    {
                        "objective": _gpr(ArchiveObjectiveSet()),
                        "feasibility": _gpr(ConstraintObjectiveSet()),
                    }
                ),
                acquisition=CompositeAcquisition(
                    {"objective": objective, "feasibility": feasibility},
                    product_combine,
                ),
            )
        )

    build(ExpectedImprovement(), ProbabilityOfFeasibility()).create_runtime(
        seed=0
    ).close()
    _assert_refused(
        build(ExpectedImprovement(), ExpectedImprovement()), "ExpectedImprovement"
    )


DIRECTED = (MeanPrediction, CORSDistance, LowerConfidenceBound)


@pytest.mark.parametrize("strategy", ("ib", "ps", "gb"))
@pytest.mark.parametrize("acquisition", DIRECTED)
def test_constraint_values_are_not_read_in_the_direction_of_the_objectives(
    acquisition: Any, strategy: str
) -> None:
    build = {**STRATEGIES, "gb": lambda **kw: GenerationBasedStrategy(0, **kw)}
    _assert_refused(
        _optimizer(
            build[strategy](
                surrogate_manager=_gpr(ConstraintObjectiveSet()),
                acquisition=acquisition(),
            )
        ),
        f"{acquisition.__name__} reads only objective values",
    )


@pytest.mark.parametrize("omitted", ("acquisition", "strategy"))
@pytest.mark.parametrize("sign", (1.0, -1.0), ids=("min", "max"))
def test_the_default_acquisition_is_refused_for_constraint_values(
    omitted: str, sign: float
) -> None:
    manager = _gpr(ConstraintObjectiveSet())
    parts: dict[str, Any] = (
        {"surrogate": manager}
        if omitted == "strategy"
        else {"strategy": PreSelectionStrategy(6, 2, surrogate_manager=manager)}
    )
    root = Optimizer(_problem(sign, True, []), termination=max_gen(2), **parts)
    _assert_refused(root, "reads only objective values")


@pytest.mark.parametrize(
    "training_set", (FeasibilityClassificationSet, TopKBipartitionSet)
)
@pytest.mark.parametrize(
    "acquisition",
    (ProbabilityOfFeasibility, ProductOfFeasibility),
    ids=lambda acquisition: acquisition.__name__,
)
def test_feasibility_probabilities_do_not_read_labels_or_ranks(
    training_set: Any, acquisition: Any
) -> None:
    strategy = PreSelectionStrategy(
        6, 2, surrogate_manager=_gpr(training_set()), acquisition=acquisition()
    )
    _assert_refused(_optimizer(strategy), acquisition.__name__, "labels")


@pytest.mark.parametrize("acquisition", DIRECTED)
def test_a_directed_acquisition_is_checked_per_channel(acquisition: Any) -> None:
    def build(feasibility: Any) -> Optimizer:
        inner = CompositeSurrogateManager(
            {
                "objective": _gpr(ArchiveObjectiveSet()),
                "feasibility": _gpr(ConstraintObjectiveSet()),
            }
        )
        return _optimizer(
            PreSelectionStrategy(
                6,
                2,
                surrogate_manager=inner,
                acquisition=CompositeAcquisition(
                    {"objective": acquisition(), "feasibility": feasibility},
                    product_combine,
                ),
            )
        )

    for reader in (ProbabilityOfFeasibility(), ProductOfFeasibility()):
        with build(reader).create_runtime(seed=0) as runtime:
            if acquisition is not CORSDistance:  # A composite passes it no x.
                runtime.run()
    _assert_refused(build(acquisition()), acquisition.__name__)


class _SmallConstraint(PointwiseAcquisition):
    """A user-written criterion that prefers small constraint values."""

    reads = ("constraint",)
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        return -prediction.value[:, 0]


@pytest.mark.parametrize("sign", (1.0, -1.0), ids=("min", "max"))
def test_a_custom_acquisition_may_read_constraint_values(
    checked_runtime: Any, sign: float
) -> None:
    points, _ = _run(
        checked_runtime,
        PreSelectionStrategy(
            12,
            2,
            surrogate_manager=GlobalSurrogateManager(
                RBFSurrogate(GaussianKernel()), ConstraintObjectiveSet()
            ),
            acquisition=_SmallConstraint(),
        ),
        sign=sign,
        constrained=True,
    )
    _assert_guided(points)


@pytest.mark.parametrize("change", ("acquisition", "training_set"))
def test_a_change_to_constraint_values_read_by_direction_is_refused(
    change: str,
) -> None:
    constraints = change == "acquisition"
    strategy = PreSelectionStrategy(
        6,
        2,
        surrogate_manager=_gpr(
            ConstraintObjectiveSet() if constraints else ArchiveObjectiveSet()
        ),
        acquisition=ProbabilityOfFeasibility() if constraints else MeanPrediction(),
    )
    command = (
        ReplaceComponent("strategy.acquisition", MeanPrediction())
        if constraints
        else ReplaceComponent(
            "strategy.surrogate_manager.training_set", ConstraintObjectiveSet()
        )
    )
    with _optimizer(strategy, termination=max_gen(5)).create_runtime(
        seed=0, on_rejection="stop"
    ) as runtime:
        runtime.step()
        before = runtime.optimizer.strategy
        runtime.request(command)
        with pytest.raises(
            ReplacementRejectedError, match="reads only objective values"
        ):
            runtime.step()
        assert runtime.optimizer.strategy is before


@pytest.mark.parametrize("acquisition", DIRECTED)
def test_objectives_and_labels_without_an_incumbent_are_accepted(
    acquisition: Any,
) -> None:
    surrogate = (
        RBFSurrogate(GaussianKernel())
        if acquisition is CORSDistance
        else SklearnGPRSurrogate()
    )
    for training_set in (ArchiveObjectiveSet(), TopKBipartitionSet()):
        with _optimizer(
            PreSelectionStrategy(
                6,
                2,
                surrogate_manager=GlobalSurrogateManager(surrogate, training_set),
                acquisition=acquisition(),
            )
        ).create_runtime(seed=0) as runtime:
            runtime.run()


CHANGES = {
    "gen_ctrl": SetParameter("strategy", "gen_ctrl", 2),
    "feedback": ReplaceComponent("strategy.feedback_builder", PredictedFeedback()),
    "acquisition": ReplaceComponent("strategy.acquisition", ExpectedImprovement()),
}


@pytest.mark.parametrize("change", tuple(CHANGES))
def test_a_change_during_a_run_is_refused_like_the_first_configuration(
    change: str,
) -> None:
    strategy = GenerationBasedStrategy(
        0,
        surrogate_manager=_gpr(TopKBipartitionSet()),
        acquisition=MeanPrediction(),
        feedback_builder=TrueOnlyFeedback(),
    )
    root = _optimizer(strategy, termination=max_gen(5))
    with root.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        before = runtime.optimizer.strategy
        runtime.request(CHANGES[change])
        with pytest.raises(ReplacementRejectedError, match="instead of objective"):
            runtime.step()
        assert runtime.optimizer.strategy is before
        assert before is not None and before.gen_ctrl == 0


@pytest.mark.parametrize("reader", ("gen_ctrl", "feedback", "acquisition"))
def test_a_new_training_set_is_checked_against_its_readers(reader: str) -> None:
    strategy = GenerationBasedStrategy(
        2 if reader == "gen_ctrl" else 0,
        surrogate_manager=_gpr(ArchiveObjectiveSet()),
        acquisition=ExpectedImprovement()
        if reader == "acquisition"
        else MeanPrediction(),
        feedback_builder=PredictedFeedback()
        if reader == "feedback"
        else TrueOnlyFeedback(),
    )
    with _optimizer(strategy, termination=max_gen(9)).create_runtime(
        seed=0, on_rejection="stop"
    ) as runtime:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.surrogate_manager.training_set", TopKBipartitionSet()
            )
        )
        with pytest.raises(ReplacementRejectedError, match="labels or ranks"):
            runtime.step()
        strategy = runtime.optimizer.strategy
        assert strategy is not None
        manager = strategy.surrogate_manager
        assert isinstance(manager.training_set, ArchiveObjectiveSet)


def test_a_pairwise_manager_without_a_strategy_gets_the_win_rate_acquisition() -> None:
    root = Optimizer(
        optional_constraint_sphere_problem(),
        surrogate=_pairwise(),
        termination=max_gen(1),
    )
    with root.create_runtime(seed=0) as runtime:
        acquisition = runtime.optimizer.strategy.acquisition
        assert isinstance(acquisition, WinRateAcquisition)
        runtime.run()


# ---------------------------------------------------------------------------
# The direction an acquisition reads
# ---------------------------------------------------------------------------


class _Directed(PointwiseAcquisition):
    """A user-written criterion that follows ``self.direction``."""

    reads = ("objective", "score")
    requires_uncertainty = False

    seen: ClassVar[list[tuple[str, list[float]]]] = []

    def __init__(self, name: str = "", fail: bool = False) -> None:
        self.name = name
        self.fail = fail

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        self.seen.append((self.name, np.array(self.direction).tolist()))
        if self.fail:
            raise RuntimeError("scoring failed")
        direction = [-1.0] if self.direction is None else self.direction
        return prediction.value @ direction


@pytest.fixture(autouse=True)
def _no_directions_seen():
    _Directed.seen.clear()


class _DirectedEvaluate(AcquisitionFunction):
    """The same criterion written on the general base class."""

    reads = ("objective", "score")
    requires_uncertainty = False

    def evaluate(  # ty: ignore[incompatible-method-override]
        self, candidates_x, prediction, archive, rng=None, *, prepared=None, progress
    ):
        return AcquisitionResult(scores=prediction.value @ self.direction)


class _Weighted(PointwiseAcquisition):
    """Leave the scoring to an acquisition inside."""

    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self) -> None:
        self.inner = _Directed()

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        return 2.0 * self.inner.score(prediction, reference, rng)


class _ReadsAnother(_Directed):
    """Read the direction of an acquisition that does not score the labels."""

    reads = ("objective", "score")
    requires_uncertainty = False

    other: ClassVar[_Directed]

    def score(self, prediction, reference=None, rng=None):
        self.seen.append(("other", np.array(self.other.direction).tolist()))
        return super().score(prediction, reference, rng)


class _NestedRun(_Directed):
    """Run an inner optimization that reads its own direction before scoring."""

    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self, mode: str) -> None:
        super().__init__("outer")
        self.mode = mode
        self.inner = Optimizer(
            _problem(1.0, False, []),
            strategy=PreSelectionStrategy(
                12,
                2,
                surrogate_manager=GlobalSurrogateManager(
                    RBFSurrogate(GaussianKernel())
                ),
                acquisition=_Directed("inner"),
            ),
            initializer=RandomInitializer(12, 8),
            termination=max_fe(14),
        )

    def score(self, prediction, reference=None, rng=None):
        if self.mode == "runtime":
            with self.inner.create_runtime(seed=0) as runtime:
                runtime.run()
        elif self.mode == "solve":
            self.solve(self.inner, key="inner")
        else:
            copy = self.branch(self.inner, key="inner")
            copy.step_once()
            copy.step_once()
        return super().score(prediction, reference, rng)


class _Threaded(_Directed):
    """Read the direction before handing the work to another thread."""

    reads = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        direction = self.direction
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: prediction.value @ direction).result()


def _inside_a_composite() -> CompositeAcquisition:
    return CompositeAcquisition({"objective": _DirectedEvaluate()}, product_combine)


@pytest.mark.parametrize(
    "acquisition",
    (
        _Directed,
        _DirectedEvaluate,
        _Weighted,
        _Threaded,
        CORSDistance,
        _inside_a_composite,
    ),
)
def test_an_acquisition_reading_its_direction_ranks_labels_upwards(
    checked_runtime: Any, acquisition: Any
) -> None:
    for sign in (1.0, -1.0):
        points, _ = _run(
            checked_runtime,
            PreSelectionStrategy(
                12,
                2,
                surrogate_manager=LABEL_MANAGERS["level"](),
                acquisition=acquisition(),
            ),
            sign=sign,
        )
        _assert_guided(points)


def _drive(acquisition: Any, manager: Any, *, error: bool = False) -> Any:
    root = Optimizer(
        _problem(1.0, False, []),
        strategy=PreSelectionStrategy(
            12, 2, surrogate_manager=manager, acquisition=acquisition
        ),
        initializer=RandomInitializer(12, 8),
        termination=max_fe(14),
    )
    with root.create_runtime(seed=0) as runtime:
        with pytest.raises(RuntimeError, match="scoring") if error else nullcontext():
            runtime.run()
        return getattr(runtime.optimizer.strategy.acquisition, "direction", None)


def test_the_direction_is_the_problems_again_after_scoring_fails() -> None:
    after = _drive(_Directed(fail=True), LABEL_MANAGERS["level"](), error=True)
    assert _Directed.seen == [("", [1.0])]
    np.testing.assert_array_equal(after, [-1.0])


def test_an_acquisition_outside_the_scoring_one_keeps_its_direction() -> None:
    _ReadsAnother.other = _Directed()
    _drive(_ReadsAnother(), LABEL_MANAGERS["level"]())
    assert _Directed.seen == [("other", None), ("", [1.0])]


@pytest.mark.parametrize("mode", ("runtime", "solve", "branch"))
def test_an_inner_run_reads_its_own_direction(mode: str) -> None:
    after = _drive(_NestedRun(mode), LABEL_MANAGERS["level"]())
    assert _Directed.seen == [("inner", [-1.0]), ("outer", [1.0])]
    np.testing.assert_array_equal(after, [-1.0])


def test_a_general_acquisition_in_a_composite_follows_its_channel() -> None:
    class Recording(_DirectedEvaluate):
        reads = ("objective", "score")
        requires_uncertainty = False

        def __init__(self, name):
            self.name = name

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
        ):
            _Directed.seen.append((self.name, np.array(self.direction).tolist()))
            return AcquisitionResult(scores=prediction.value @ self.direction)

    objective = GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))
    _drive(
        CompositeAcquisition(
            {"objective": Recording("label"), "value": Recording("value")},
            product_combine,
        ),
        CompositeSurrogateManager(
            {"objective": LABEL_MANAGERS["level"](), "value": objective}
        ),
    )
    assert _Directed.seen == [("label", [1.0]), ("value", [-1.0])]


def test_each_channel_of_nested_composites_has_its_own_direction() -> None:
    _drive(
        CompositeAcquisition(
            {
                "objective": CompositeAcquisition(
                    {"objective": _Directed("label")}, product_combine
                ),
                "value": _Directed("value"),
            },
            product_combine,
        ),
        CompositeSurrogateManager(
            {
                "objective": LABEL_MANAGERS["level"](),
                "value": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            }
        ),
    )
    assert _Directed.seen == [("label", [1.0]), ("value", [-1.0])]


def test_one_acquisition_on_two_channels_follows_each_channel() -> None:
    label = PredictionChannel(np.array([[0.0], [1.0]]))
    label.kind = "score"
    prediction = SurrogatePrediction(
        channels={"label": label, "value": PredictionChannel(np.array([[1.0], [2.0]]))}
    )
    shared = _Directed()
    result = CompositeAcquisition({"label": shared, "value": shared}, sum).evaluate(
        np.zeros((2, DIM)),
        prediction,
        archive_from_rows([[0.0] * DIM], f=[[0.0]]),
        prepared={"label": None, "value": None},
        **acquisition_call_arguments(),
    )
    assert _Directed.seen == [("", [1.0]), ("", None)]
    np.testing.assert_array_equal(result.scores, [-1.0, -1.0])


def test_one_label_column_is_scored_on_a_multi_objective_problem() -> None:
    problem = _constrained_two_objectives(2)
    with Optimizer(
        problem,
        strategy=PreSelectionStrategy(
            6,
            2,
            surrogate_manager=_gpr(TopKBipartitionSet()),
            acquisition=MeanPrediction(),
        ),
        initializer=RandomInitializer(8, 6),
        termination=max_gen(1),
    ).create_runtime(seed=0) as runtime:
        runtime.run()


def test_a_run_without_a_surrogate_is_not_checked() -> None:
    with _optimizer(DirectStrategy()).create_runtime(seed=0) as runtime:
        runtime.run()


def _misspelled() -> TrainingSet:
    own = type(
        "Own", (TopKBipartitionSet,), {"target_kind": property(lambda _: "label")}
    )
    return own()


def _misspelled_pairs() -> PairwiseComparisonSet:
    training_set = PairwiseComparisonSet()
    training_set.target_kind = "label"
    return training_set


def _assert_names_the_kinds(refusal: Any) -> None:
    assert (
        ".target_kind is 'label'; use one of 'objective', 'score', 'constraint'"
    ) in str(refusal.value)


@pytest.mark.parametrize(
    "manager",
    (
        lambda: _gpr(_misspelled()),
        lambda: CompositeSurrogateManager({"objective": _gpr(_misspelled())}),
        lambda: PairwiseSurrogateManager(_WinnerOracle(), _misspelled_pairs()),
    ),
    ids=("global", "composite", "pairwise"),
)
def test_an_unknown_target_kind_is_refused(manager: Any) -> None:
    root = _optimizer(PreSelectionStrategy(6, 2, surrogate_manager=manager()))
    with pytest.raises(ConfigurationError) as refusal:
        root.create_runtime(seed=0)
    assert refusal.value.code == "unknown_declared_value"
    _assert_names_the_kinds(refusal)


def test_an_unknown_target_kind_is_refused_during_a_run() -> None:
    root = _optimizer(
        PreSelectionStrategy(6, 2, surrogate_manager=_gpr(TopKBipartitionSet()))
    )
    with root.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.surrogate_manager.training_set", _misspelled())
        )
        with pytest.raises(ReplacementRejectedError) as refusal:
            runtime.step()
    _assert_names_the_kinds(refusal)


@pytest.mark.parametrize(
    "bundled, kind",
    [
        (ArchiveObjectiveSet, "objective"),
        (KNNObjectiveSet, "objective"),
        (FeasibilityClassificationSet, "score"),
        (TopKBipartitionSet, "score"),
        (LevelBasedSet, "score"),
        (PairwiseComparisonSet, "score"),
        (ReferencePointComparisonSet, "score"),
        (ConstraintObjectiveSet, "constraint"),
        (KNNConstraintObjectiveSet, "constraint"),
    ],
)
def test_a_subclass_that_builds_the_same_inherits_the_target_kind(
    bundled: Any, kind: str
) -> None:
    class Derived(bundled):
        pass

    assert bundled.target_kind == Derived.target_kind == kind


def _build(
    self,
    archive,
    population,
    candidate_x=None,
    *,
    comparator=None,
    feature_encoder=None,
):
    return TrainingData(archive.get_array("x"), archive.get_array("f"))


def _own_build(base: Any, **attributes: Any) -> Any:
    return type("Own", (base,), {"build": _build, **attributes})


@pytest.mark.parametrize(
    ("base", "inherited"),
    (
        (TrainingSet, ""),
        (
            ArchiveObjectiveSet,
            "\nIf it keeps what ArchiveObjectiveSet does, copy the parent's line: "
            "target_kind = 'objective'",
        ),
        (
            TopKBipartitionSet,
            "\nIf it keeps what TopKBipartitionSet does, copy the parent's line: "
            "target_kind = 'score'",
        ),
    ),
)
def test_a_set_that_builds_without_a_target_kind_is_refused(
    base: Any, inherited: str
) -> None:
    with pytest.raises(ConfigurationError) as refusal:
        _own_build(base)
    assert refusal.value.code == "missing_declaration"
    assert str(refusal.value) == (
        "Own defines build() but does not declare what train_y holds. "
        "Add one of these lines to the class:\n"
        "    target_kind = 'objective'  # objective values\n"
        "    target_kind = 'score'  # labels or ranks, larger is better\n"
        "    target_kind = 'constraint'  # constraint values" + inherited
    )


def test_the_hook_of_the_bundled_sets_needs_a_target_kind_too() -> None:
    def rows(self, archive, population, candidate_x, comparator, feature_encoder):
        raise NotImplementedError

    with pytest.raises(ConfigurationError, match=r"Own defines _build\(\) but"):
        type("Own", (TopKBipartitionSet,), {"_build": rows})


def test_a_mixin_cannot_hand_its_build_to_a_set() -> None:
    mixin = type("Mixin", (), {"build": _build, "target_kind": "score"})
    with pytest.raises(ConfigurationError) as refusal:
        type("Own", (mixin, TopKBipartitionSet), {})
    assert refusal.value.code == "role_definition_location"


@pytest.mark.parametrize("value", ("label", None, 1, ["score"]))
def test_an_unknown_target_kind_is_refused_when_the_class_is_defined(
    value: Any,
) -> None:
    with pytest.raises(ConfigurationError) as refusal:
        _own_build(TrainingSet, target_kind=value)
    assert refusal.value.code == "unknown_declared_value"
    assert str(refusal.value) == (
        f"Own.target_kind is {value!r}; use one of 'objective', 'score', 'constraint'"
    )


def _kind_removed() -> TrainingSet:
    own = _own_build(TopKBipartitionSet, target_kind="score")
    del own.target_kind
    return own()


def _build_assigned() -> TrainingSet:
    class Own(TopKBipartitionSet):
        reads = ("objective", "score")
        requires_uncertainty = False
        pass

    Own.build = _build
    return Own()


def test_build_and_target_kind_of_two_sets_need_a_declaration() -> None:
    objective = _own_build(TrainingSet, target_kind="objective")
    with pytest.raises(ConfigurationError) as refusal:
        type("Mixed", (TopKBipartitionSet, objective), {})
    assert refusal.value.code == "missing_declaration"
    assert str(refusal.value).startswith(
        "Mixed takes build() from Own and target_kind from TopKBipartitionSet, "
        "so it does not declare what train_y holds."
    )
    first = type("First", (objective, TopKBipartitionSet), {})
    stated = type(
        "Stated", (TopKBipartitionSet, objective), {"target_kind": "objective"}
    )
    kinds = [_gpr(cls())._prediction_kind() for cls in (first, stated)]
    assert kinds == ["objective", "objective"]


def _mixed_later() -> TrainingSet:
    class Other(TrainingSet):
        pass

    class Own(TopKBipartitionSet, Other):
        pass

    Other.build = _build
    return Own()


def _broken_property() -> TrainingSet:
    return type(
        "Own", (TopKBipartitionSet,), {"target_kind": property(lambda self: self.gone)}
    )()


def _empty_slot() -> TrainingSet:
    return type("Own", (TopKBipartitionSet,), {"__slots__": ("target_kind",)})()


@pytest.mark.parametrize("training_set", (_broken_property, _empty_slot))
def test_an_unreadable_target_kind_is_refused_wherever_it_is_read(
    training_set: Any,
) -> None:
    message = r"Own\.target_kind cannot be read \(.*\); use one of 'objective', 'sc"
    manager = _gpr(training_set())
    with pytest.raises(ConfigurationError, match=message):
        manager._prediction_kind()
    with pytest.raises(ConfigurationError, match=message) as refusal:
        _optimizer(
            PreSelectionStrategy(6, 2, surrogate_manager=manager)
        ).create_runtime(seed=0)
    assert refusal.value.code == "unknown_declared_value"

    root = _optimizer(
        PreSelectionStrategy(6, 2, surrogate_manager=_gpr(TopKBipartitionSet()))
    )
    with root.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.surrogate_manager.training_set", training_set())
        )
        with pytest.raises(ReplacementRejectedError, match=message):
            runtime.step()


def _nothing_built() -> TrainingSet:
    class Own(TrainingSet):
        pass

    return Own()


@pytest.mark.parametrize(
    "training_set, subject",
    (
        (_kind_removed, "Own defines build() but does not"),
        (_build_assigned, "Own defines build() but does not"),
        (_nothing_built, "Own does not"),
        (
            _mixed_later,
            "Own takes build() from Other and target_kind from "
            "TopKBipartitionSet, so it does not",
        ),
    ),
)
def test_a_class_left_without_a_target_kind_is_refused_at_the_start_and_at_a_change(
    training_set: Any, subject: str
) -> None:
    message = f"{subject} declare what train_y holds."
    root = _optimizer(
        PreSelectionStrategy(6, 2, surrogate_manager=_gpr(training_set()))
    )
    with pytest.raises(ConfigurationError) as refusal:
        root.create_runtime(seed=0)
    assert refusal.value.code == "missing_declaration"
    assert message in str(refusal.value)

    root = _optimizer(
        PreSelectionStrategy(6, 2, surrogate_manager=_gpr(TopKBipartitionSet()))
    )
    with root.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.surrogate_manager.training_set", training_set())
        )
        with pytest.raises(ReplacementRejectedError) as rejected:
            runtime.step()
    assert message in str(rejected.value)


def _kind_assigned() -> TrainingSet:
    own = _own_build(TopKBipartitionSet, target_kind="objective")
    own.target_kind = "score"
    return own()


def _computed() -> TrainingSet:
    return _own_build(TrainingSet, target_kind=property(lambda self: "score"))()


def _on_the_instance() -> TrainingSet:
    own = _own_build(TrainingSet, target_kind="objective")()
    own.target_kind = "score"
    return own


def _instance_of_an_assigned_build() -> TrainingSet:
    training_set = _build_assigned()
    training_set.target_kind = "score"
    return training_set


@pytest.mark.parametrize(
    "training_set",
    (_kind_assigned, _computed, _on_the_instance, _instance_of_an_assigned_build),
)
def test_a_target_kind_given_later_is_the_one_in_use(training_set: Any) -> None:
    assert _gpr(training_set())._prediction_kind() == "score"
    _assert_refused(
        _reading_labels(ExpectedImprovement(), 1, training_set), "ExpectedImp", "labels"
    )


def test_a_derived_label_set_is_still_read_as_labels() -> None:
    class Derived(TopKBipartitionSet):
        pass

    _assert_refused(
        _reading_labels(ExpectedImprovement(), 1, Derived), "ExpectedImp", "labels"
    )


@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_a_declared_label_set_guides_a_regression_surrogate(
    checked_runtime: Any, sign: float
) -> None:
    points, _ = _run(
        checked_runtime,
        PreSelectionStrategy(
            20,
            2,
            surrogate_manager=GlobalSurrogateManager(
                _RankOracle(), _WorstRowsAreZero()
            ),
        ),
        sign=sign,
    )
    _assert_guided(points)


class _TwoRows(Surrogate):
    """Predict (1, 4) and (3, 1) for the two candidates it is asked about."""

    default_transform: ClassVar = {"x": None}

    def __init__(self) -> None:
        self.asked: list[np.ndarray] = []

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        pass

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        self.asked.append(np.array(test_x))
        value = np.array([[1.0, 4.0], [3.0, 1.0]])
        return SurrogatePrediction.objective(value, x=np.array(test_x))


def _two_objectives(sign: float, requested: list) -> Problem:
    def func(x: Any) -> np.ndarray:
        requested.append(np.array(x, dtype=float))
        return np.array([x @ x, (x - 1.0) @ (x - 1.0)])

    return Problem(
        func,
        dim=DIM,
        n_obj=2,
        lb=[-5.0] * DIM,
        ub=[5.0] * DIM,
        direction=np.array([sign, sign]),
    )


@pytest.mark.parametrize("wrap", (lambda acq: acq, _nest), ids=("plain", "nested"))
@pytest.mark.parametrize("weighted", (MeanPrediction, CORSDistance))
@pytest.mark.parametrize(
    "sign, weights, chosen",
    [(-1.0, None, 1), (-1.0, [2.0, 1.0], 0), (1.0, None, 0), (1.0, [2.0, 1.0], 1)],
)
def test_weights_choose_the_row_calculated_by_hand(
    sign: float, weights: Any, chosen: int, weighted: Any, wrap: Any
) -> None:
    requested: list[np.ndarray] = []
    options = {} if weighted is MeanPrediction else {"search_pattern": (0.0,)}
    root = Optimizer(
        _two_objectives(sign, requested),
        strategy=PreSelectionStrategy(
            2,
            1,
            surrogate_manager=GlobalSurrogateManager(_TwoRows()),
            acquisition=wrap(weighted(weights=weights, **options)),
        ),
        initializer=RandomInitializer(8, 8),
        termination=max_gen(1),
    )
    with root.create_runtime(seed=0) as runtime:
        runtime.run()
        surrogate = runtime.optimizer.strategy.surrogate_manager.surrogate
        asked = surrogate.asked[-1]
    np.testing.assert_array_equal(requested[-1], asked[chosen])


def _weighing(acquisition: Any, manager: Any = None) -> Optimizer:
    return Optimizer(
        _constrained_two_objectives(2),
        strategy=PreSelectionStrategy(
            6,
            2,
            surrogate_manager=manager or _gpr(ArchiveObjectiveSet()),
            acquisition=acquisition,
        ),
        initializer=RandomInitializer(8, 8),
        termination=max_gen(2),
    )


@pytest.mark.parametrize("wrap", (lambda acq: acq, _nest), ids=("plain", "nested"))
@pytest.mark.parametrize("weighted", (MeanPrediction, CORSDistance, MaxUncertainty))
@pytest.mark.parametrize("count", (1, 3))
def test_a_wrong_number_of_weights_is_refused(
    weighted: Any, count: int, wrap: Any
) -> None:
    wrong = weighted(weights=[1.0] * count)
    with pytest.raises(ConfigurationError, match=rf"weights \({count}\)") as refusal:
        _weighing(wrap(wrong)).create_runtime(seed=0)
    assert refusal.value.code == "objective_count_mismatch"
    with _weighing(MeanPrediction()).create_runtime(
        seed=0, on_rejection="stop"
    ) as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.acquisition", wrap(wrong)))
        with pytest.raises(ReplacementRejectedError, match="n_obj"):
            runtime.step()


def test_negative_weights_set_after_construction_are_refused_at_the_start() -> None:
    acquisition = MeanPrediction(weights=[1.0, 1.0])
    acquisition.weights = [-1.0, 1.0]
    with pytest.raises(ConfigurationError, match="must hold") as refusal:
        _weighing(acquisition).create_runtime(seed=0)
    assert refusal.value.code == "invalid_acquisition_weights"


def test_weights_of_an_acquisition_with_its_own_scoring_are_left_alone() -> None:
    class Own(MeanPrediction):
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            return prediction.value[:, 0]

    with _weighing(Own(weights=[1.0] * 5)).create_runtime(seed=0) as runtime:
        runtime.run()


@pytest.mark.parametrize("weighted", (MeanPrediction, MaxUncertainty))
def test_weights_of_the_objectives_do_not_apply_to_labels(weighted: Any) -> None:
    with _weighing(
        weighted(weights=[2.0, 1.0]), _gpr(TopKBipartitionSet())
    ).create_runtime(seed=0) as runtime:
        runtime.run()


class _OwnConstraintSet(ConstraintObjectiveSet):
    """Hand over the constraint value twice."""

    target_kind = "constraint"

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        data = super().build(archive, population, feature_encoder=feature_encoder)
        return TrainingData(data.train_x, np.repeat(data.train_y, 2, axis=1))


def _weighing_constraints(training_set: Any, weights: list, nested: bool) -> Optimizer:
    manager = _gpr(training_set)
    if nested:
        manager = CompositeSurrogateManager({"objective": manager})
    return _weighing(
        CompositeAcquisition(
            {"objective": MeanPrediction(), "g": MaxUncertainty(weights=weights)},
            product_combine,
        ),
        CompositeSurrogateManager(
            {"objective": _gpr(ArchiveObjectiveSet()), "g": manager}
        ),
    )


CONSTRAINT_SETS = pytest.mark.parametrize(
    "training_set", (ConstraintObjectiveSet, KNNConstraintObjectiveSet)
)


@CONSTRAINT_SETS
@pytest.mark.parametrize("nested", (False, True))
def test_uncertainty_weights_on_a_constraint_channel_count_constraints(
    training_set: Any, nested: bool
) -> None:
    accepted = _weighing_constraints(training_set(), [2.0], nested)
    with accepted.create_runtime(seed=0) as runtime:
        runtime.step()
    refused = _weighing_constraints(training_set(), [2.0, 1.0], nested)
    with pytest.raises(ConfigurationError, match="n_constraints") as refusal:
        refused.create_runtime(seed=0)
    assert refusal.value.code == "constraint_count_mismatch"


def test_a_wrong_number_of_constraint_weights_is_refused_during_a_run() -> None:
    root = _weighing(MaxUncertainty(weights=[1.0]), _gpr(ConstraintObjectiveSet()))
    with root.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(SetParameter("strategy.acquisition", "weights", [1.0, 2.0]))
        with pytest.raises(ReplacementRejectedError, match="n_constraints"):
            runtime.step()
        strategy: Any = runtime.optimizer.strategy
        assert list(strategy.acquisition.weights) == [1.0]
        runtime.run()


def test_weights_are_not_counted_where_the_acquisition_is_refused() -> None:
    root = _weighing(MeanPrediction(weights=[2.0, 1.0]), _gpr(ConstraintObjectiveSet()))
    with pytest.raises(ConfigurationError) as refusal:
        root.create_runtime(seed=0)
    assert [item.code for item in refusal.value.diagnostics] == [
        "prediction_kind_mismatch"
    ]


def test_constraint_values_of_a_custom_set_may_have_other_columns() -> None:
    root = _weighing(MaxUncertainty(weights=[1.0, 2.0]), _gpr(_OwnConstraintSet()))
    with root.create_runtime(seed=0) as runtime:
        runtime.run()


class _DeclaredObjective(ArchiveObjectiveSet):
    target_kind = "objective"


class _InheritedObjective(_DeclaredObjective):
    pass


def _declared_on_the_instance() -> TrainingSet:
    training_set = ArchiveObjectiveSet()
    training_set.target_kind = "objective"
    return training_set


class _DeclaredNeighbors(KNNObjectiveSet):
    target_kind = "objective"


def test_the_bundled_neighbors_count_as_labels_with_a_comparison_surrogate() -> None:
    def root(training_set: Any) -> Optimizer:
        manager = LocalSurrogateManager(_OracleClassifier(), training_set)
        return _optimizer(GenerationBasedStrategy(1, surrogate_manager=manager))

    _assert_refused(root(KNNObjectiveSet()), "gen_ctrl", "labels")
    root(_DeclaredNeighbors()).create_runtime(seed=0).close()


class _TwoProbabilities(ComparisonSurrogate):
    """Predict 0.1 and 0.9 for the two candidates it is asked about."""

    default_transform: ClassVar = {"x": None}

    def __init__(self) -> None:
        self.asked: list[np.ndarray] = []

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        pass

    def predict_proba(self, test_x: np.ndarray) -> SurrogatePrediction:
        self.asked.append(np.array(test_x))
        return SurrogatePrediction.objective(np.array([[0.1], [0.9]]))


@pytest.mark.parametrize("nested", (False, True))
@pytest.mark.parametrize(
    "training_set, sign, chosen",
    [
        (_DeclaredObjective, 1.0, 0),
        (_InheritedObjective, 1.0, 0),
        (_declared_on_the_instance, 1.0, 0),
        (_DeclaredObjective, -1.0, 1),
        (ArchiveObjectiveSet, 1.0, 1),
    ],
)
def test_a_declared_objective_stays_one_with_a_comparison_surrogate(
    training_set: Any, sign: float, chosen: int, nested: bool
) -> None:
    requested: list[np.ndarray] = []
    manager: Any = GlobalSurrogateManager(_TwoProbabilities(), training_set())
    if nested:
        manager = CompositeSurrogateManager({"objective": manager})
    root = Optimizer(
        _problem(sign, False, requested),
        strategy=PreSelectionStrategy(2, 1, surrogate_manager=manager),
        initializer=RandomInitializer(8, 8),
        termination=max_gen(1),
    )
    with root.create_runtime(seed=0) as runtime:
        runtime.run()
        held = runtime.optimizer.strategy.surrogate_manager
        held = held.managers["objective"] if nested else held
        asked = held.surrogate.asked[-1]
    np.testing.assert_array_equal(requested[-1], asked[chosen])


class _DirectedReference(_Directed):
    """Follow ``self.direction`` in the reference as well."""

    def compute_reference(self, archive, rng=None):
        self.seen.append((f"{self.name} reference", np.array(self.direction).tolist()))


class _OwnPrepare(CompositeAcquisition):
    def prepare(self, archive, rng=None, *, progress):  # ty: ignore[incompatible-method-override]
        return super().prepare(archive, rng, progress=progress)


def _label_and(value: Any) -> CompositeSurrogateManager:
    return CompositeSurrogateManager(
        {"objective": LABEL_MANAGERS["level"](), "value": value}
    )


@pytest.mark.parametrize("composite", (CompositeAcquisition, _OwnPrepare))
def test_the_reference_of_each_channel_uses_its_own_direction(composite: Any) -> None:
    channels = {name: _DirectedReference(name) for name in ("objective", "value")}
    _drive(
        composite(channels, product_combine),
        _label_and(GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))),
    )
    assert _Directed.seen == [
        ("objective reference", [1.0]),
        ("value reference", [-1.0]),
        ("objective", [1.0]),
        ("value", [-1.0]),
    ]


@pytest.mark.parametrize("sign", (1.0, -1.0), ids=("min", "max"))
def test_a_label_channel_does_not_change_expected_improvement(
    checked_runtime: Any, sign: float
) -> None:
    alone, beside_labels = (
        _run(
            checked_runtime,
            PreSelectionStrategy(12, 2, surrogate_manager=manager, acquisition=reader),
            sign=sign,
        )[0]
        for manager, reader in (
            (_gpr(ArchiveObjectiveSet()), ExpectedImprovement()),
            (
                _label_and(_gpr(ArchiveObjectiveSet())),
                CompositeAcquisition({"value": ExpectedImprovement()}, product_combine),
            ),
        )
    )
    np.testing.assert_array_equal(alone, beside_labels)


@pytest.mark.parametrize("sign", (1.0, -1.0), ids=("min", "max"))
def test_a_projected_win_rate_is_larger_is_better(
    checked_runtime: Any, sign: float
) -> None:
    direct, projected = (
        _run(
            checked_runtime,
            PreSelectionStrategy(
                12,
                2,
                surrogate_manager=LABEL_MANAGERS["pairwise"](),
                acquisition=acquisition,
            ),
            sign=sign,
        )[0]
        for acquisition in (
            WinRateAcquisition(),
            CompositeAcquisition({"win_rate": MeanPrediction()}, product_combine),
        )
    )
    np.testing.assert_array_equal(direct, projected)


NESTED_MISMATCHES = {
    "labels": (lambda: _gpr(TopKBipartitionSet()), ExpectedImprovement, "objective"),
    "constraints": (
        lambda: _gpr(ConstraintObjectiveSet()),
        MeanPrediction,
        "objective",
    ),
    "win_rate": (_pairwise, ExpectedImprovement, "win_rate"),
}


@pytest.mark.parametrize("depth", (1, 2, 3))
@pytest.mark.parametrize("kind", tuple(NESTED_MISMATCHES))
def test_a_nested_reader_is_checked_against_the_channel_it_reads(
    kind: str, depth: int
) -> None:
    manager, reader, channel = NESTED_MISMATCHES[kind]
    _assert_refused(
        _optimizer(
            PreSelectionStrategy(
                6,
                2,
                surrogate_manager=manager(),
                acquisition=_nest(reader(), channel, depth),
            )
        ),
        reader.__name__,
        kind,
    )


def test_a_nested_reader_of_an_objective_channel_is_accepted() -> None:
    strategy = PreSelectionStrategy(
        6,
        2,
        surrogate_manager=CompositeSurrogateManager(
            {
                "objective": _gpr(TopKBipartitionSet()),
                "value": _gpr(ArchiveObjectiveSet()),
            }
        ),
        acquisition=_nest(ExpectedImprovement(), "value"),
    )
    with _optimizer(strategy).create_runtime(seed=0) as runtime:
        runtime.run()


def test_a_change_to_a_nested_reader_is_refused() -> None:
    strategy = PreSelectionStrategy(
        6, 2, surrogate_manager=_gpr(TopKBipartitionSet()), acquisition=MeanPrediction()
    )
    with _optimizer(strategy, termination=max_gen(5)).create_runtime(
        seed=0, on_rejection="stop"
    ) as runtime:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.acquisition", _nest(ExpectedImprovement()))
        )
        with pytest.raises(ReplacementRejectedError, match="ExpectedImprovement"):
            runtime.step()


class _Forwarding(GlobalSurrogateManager):
    """Forward ``predict``, so that its meaning is not known in advance."""

    predicts = "unknown"
    provides_uncertainty = "unknown"

    def predict(self, candidates_x, archive, **options):
        return super().predict(candidates_x, archive, **options)


class _Holder(AcquisitionFunction):
    """Hand the prediction to an acquisition inside."""

    reads = ("objective", "score", "constraint")
    requires_uncertainty = False

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def evaluate(  # ty: ignore[incompatible-method-override]
        self, candidates_x, prediction, archive, rng=None, *, prepared=None, progress
    ):
        return self.inner.evaluate(candidates_x, prediction, archive, progress=progress)


@pytest.mark.parametrize(
    "training_set, acquisition",
    [
        (TopKBipartitionSet, ExpectedImprovement),
        (TopKBipartitionSet, BatchExpectedImprovement),
        (TopKBipartitionSet, lambda: _nest(ExpectedImprovement())),
        (TopKBipartitionSet, lambda: _Holder(ExpectedImprovement())),
        (TopKBipartitionSet, lambda: _Holder(BatchExpectedImprovement())),
        (ConstraintObjectiveSet, MeanPrediction),
    ],
)
def test_the_returned_channel_is_checked_when_the_manager_does_not_tell(
    training_set: Any, acquisition: Any
) -> None:
    strategy = PreSelectionStrategy(
        6,
        2,
        surrogate_manager=_Forwarding(SklearnGPRSurrogate(), training_set()),
        acquisition=acquisition(),
    )
    with (
        _optimizer(strategy).create_runtime(seed=0) as runtime,
        pytest.raises(ConfigurationError, match="For example, use PreSel") as refusal,
    ):
        runtime.run()
    assert refusal.value.code == "prediction_kind_mismatch"


class _SmallMean(MeanPrediction):
    reads = ("constraint",)
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        return -prediction.value[:, 0]


class _OwnComparison(ExpectedImprovement):
    """Replace both the bundled score and the bundled reference."""

    reads = ("score",)
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return 0.5

    def score(self, prediction, reference=None, rng=None):
        return prediction.value[:, 0] - reference


class _RenamedMean(MeanPrediction):
    def __init__(self) -> None:
        super().__init__()


@pytest.mark.parametrize(
    "training_set, acquisition",
    [(ConstraintObjectiveSet, _SmallMean), (TopKBipartitionSet, _OwnComparison)],
)
def test_a_subclass_with_its_own_scoring_is_not_refused(
    training_set: Any, acquisition: Any
) -> None:
    strategy = PreSelectionStrategy(
        6, 2, surrogate_manager=_gpr(training_set()), acquisition=acquisition()
    )
    with _optimizer(strategy).create_runtime(seed=0) as runtime:
        runtime.run()


def _scaled(base: Any) -> Any:
    class Scaled(base):
        reads = ("objective", "score", "constraint")
        requires_uncertainty = True

        def score(self, prediction, reference=None, rng=None):
            return 2 * super().score(prediction, reference, rng)

    return Scaled


def _fixed(base: Any) -> Any:
    class Fixed(base):
        def compute_reference(self, archive, rng=None):
            return 0.5

    return Fixed


def _own_score(base: Any) -> Any:
    class OwnScore(base):
        reads = ("objective", "score", "constraint")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            return prediction.value[:, 0]

    return OwnScore


def _own_prepare(base: Any) -> Any:
    class OwnPrepare(_own_score(base)):
        def prepare(self, archive, rng=None, *, progress):
            return super().prepare(archive, rng, progress=progress)

    return OwnPrepare


COMPARING = (
    (ExpectedImprovement, 1),
    (EHVIAcquisition, 2),
    (SMSEGOAcquisition, 2),
    (ParEGOAcquisition, 2),
)


def _reading_labels(acquisition: Any, n_obj: int, training_set: Any) -> Optimizer:
    return _optimizer(
        PreSelectionStrategy(
            6, 2, surrogate_manager=_gpr(training_set()), acquisition=acquisition
        ),
        n_obj,
    )


@pytest.mark.parametrize("change", (_scaled, _fixed, _own_score))
@pytest.mark.parametrize("base, n_obj", COMPARING)
def test_a_subclass_that_keeps_half_of_the_comparison_is_refused(
    base: Any, n_obj: int, change: Any
) -> None:
    subclass = change(base)
    _assert_refused(
        _reading_labels(subclass(), n_obj, TopKBipartitionSet),
        subclass.__name__,
        "labels",
    )


@pytest.mark.parametrize(
    "change",
    (lambda base: _scaled(_fixed(base)), _own_prepare),
    ids=("score", "reference"),
)
@pytest.mark.parametrize("training_set", (TopKBipartitionSet, ConstraintObjectiveSet))
@pytest.mark.parametrize("base, n_obj", COMPARING)
def test_entering_the_bundled_comparison_through_super_is_refused(
    base: Any, n_obj: int, training_set: Any, change: Any
) -> None:
    class Entered(change(base)):
        """The start check cannot tell what these methods do."""

        reads = ("objective", "score", "constraint")
        requires_uncertainty = True

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
        ):
            return super().evaluate(
                candidates_x, prediction, archive, rng, progress=progress
            )

    root = _reading_labels(Entered(), n_obj, training_set)
    with (
        root.create_runtime(seed=0) as runtime,
        pytest.raises(ConfigurationError, match="Entered compares") as refusal,
    ):
        runtime.run()
    assert refusal.value.code == "prediction_kind_mismatch"


def test_a_subclass_of_joint_improvement_calling_it_is_refused() -> None:
    class Joint(BatchExpectedImprovement):
        reads = ("objective", "score", "constraint")
        requires_uncertainty = True

        def evaluate(  # ty: ignore[incompatible-method-override]
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
        ):
            return super().evaluate(
                candidates_x, prediction, archive, rng, progress=progress
            )

    with (
        _reading_labels(Joint(), 1, TopKBipartitionSet).create_runtime(
            seed=0
        ) as runtime,
        pytest.raises(ConfigurationError, match="Joint compares"),
    ):
        runtime.run()


def test_a_fixed_reference_with_its_own_score_is_not_refused() -> None:
    acquisition = _own_score(ExpectedImprovement)(reference=0.5)
    with _reading_labels(acquisition, 1, TopKBipartitionSet).create_runtime(
        seed=0
    ) as runtime:
        runtime.run()


def test_a_subclass_that_compares_objectives_still_runs() -> None:
    acquisition = _scaled(ExpectedImprovement)()
    with _reading_labels(acquisition, 1, ArchiveObjectiveSet).create_runtime(
        seed=0
    ) as runtime:
        runtime.run()


def test_a_subclass_that_keeps_the_scoring_is_refused() -> None:
    strategy = PreSelectionStrategy(
        6,
        2,
        surrogate_manager=_gpr(ConstraintObjectiveSet()),
        acquisition=_RenamedMean(),
    )
    _assert_refused(_optimizer(strategy), "_RenamedMean")


@pytest.mark.parametrize(
    "training_set, acquisition, recorded",
    [
        (ArchiveObjectiveSet, MeanPrediction, True),
        (TopKBipartitionSet, MeanPrediction, False),
        (ConstraintObjectiveSet, ProbabilityOfFeasibility, False),
    ],
)
def test_history_records_only_objective_predictions(
    training_set: Any, acquisition: Any, recorded: bool
) -> None:
    strategy = PreSelectionStrategy(
        6, 2, surrogate_manager=_gpr(training_set()), acquisition=acquisition()
    )
    with _optimizer(strategy).create_runtime(
        seed=0, history_channels=["surrogate_accuracy", "decision_candidates"]
    ) as runtime:
        runtime.run()
        history = runtime.result().history
    assert history is not None
    pairs = history.blocks("surrogate_accuracy", "predicted")
    assert sum(len(block) for block in pairs) == (4 if recorded else 0)
    for name in ("prediction_mean", "prediction_std"):
        blocks = history.blocks("decision_candidates", name)
        assert blocks
        assert all(np.isfinite(block).all() == recorded for block in blocks)
    for block in history.blocks("decision_candidates", "acquisition_scores"):
        assert np.isfinite(block).all()


# ---------------------------------------------------------------------------
# Algorithms that need a value for every candidate
# ---------------------------------------------------------------------------


def _pymoo(partial: bool, count: int = 8) -> Any:
    ga = pytest.importorskip("pymoo.algorithms.soo.nonconvex.ga")
    from saealib.algorithms.pymoo_algorithm import PymooAlgorithm

    return PymooAlgorithm(
        ga.GA(pop_size=8, n_offsprings=count), allow_partial_tell=partial
    )


def _deap(partial: bool, count: int = 8) -> Any:
    cma = pytest.importorskip("deap.cma")
    from saealib.algorithms.deap_algorithm import DeapGenerateUpdateAlgorithm

    return DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.0] * DIM, 1.0, lambda_=count, mu=max(1, count // 2)),
        allow_partial_tell=partial,
    )


def _adapted(
    adapter: Any,
    ratio: float = 0.5,
    *,
    partial: bool = False,
    count: int = 8,
    training_set: Any = TopKBipartitionSet,
    manager: Any = GlobalSurrogateManager,
    hard_max_fe: int | None = None,
    **options: Any,
) -> tuple[Optimizer, list]:
    requested: list = []
    strategy = IndividualBasedStrategy(
        ratio,
        algorithm=adapter(partial, count),
        surrogate_manager=manager(SklearnGPRSurrogate(), training_set()),
        **options,
    )
    root = Optimizer(
        _problem(1.0, False, requested, hard_max_fe),
        strategy=strategy,
        initializer=RandomInitializer(8, 8),
        termination=max_gen(3),
    )
    return root, requested


ADAPTERS = pytest.mark.parametrize("adapter", (_pymoo, _deap))
SKIPPING = pytest.mark.parametrize(
    "options",
    (
        {},
        {"evaluation_planner": RatioEvaluation(0.5)},
        {"evaluation_planner": TopKEvaluation(4)},
        {"feedback_builder": TrueOnlyFeedback()},
        {"feedback_builder": ComparatorWorstFallback(TrueOnlyFeedback())},
    ),
    ids=("default", "ratio", "top_k", "true_only", "fallback_without_rows"),
)


def _assert_advice(refusal: Any) -> None:
    for way in (
        "evaluation_ratio=1.0",
        "allow_partial_tell=True",
        "ComparatorWorstFallback()",
        "EvaluateAll()",
    ):
        assert way in str(refusal.value)


@SKIPPING
def test_a_fixed_number_of_candidates_is_refused_before_any_evaluation(
    options: dict,
) -> None:
    root, requested = _adapted(_deap, **options)
    with pytest.raises(ConfigurationError, match="every candidate") as refusal:
        root.create_runtime(seed=0)
    _assert_advice(refusal)
    assert requested == []


@SKIPPING
@pytest.mark.parametrize("budget", (None, 12))
def test_an_open_number_of_candidates_is_refused_before_evaluating_them(
    options: dict, budget: int | None
) -> None:
    root, requested = _adapted(_pymoo, hard_max_fe=budget, **options)
    with (
        root.create_runtime(seed=0) as runtime,
        pytest.raises(ConfigurationError, match="every candidate") as refusal,
    ):
        runtime.run()
    _assert_advice(refusal)
    assert len(requested) == 8


@ADAPTERS
@pytest.mark.parametrize(
    "count, planner",
    [(1, None), (1, RatioEvaluation(0.5)), (4, TopKEvaluation(4))],
    ids=("one", "one_by_ratio", "top_k"),
)
def test_a_plan_that_covers_every_candidate_is_accepted(
    checked_runtime: Any, adapter: Any, count: int, planner: Any
) -> None:
    root, requested = _adapted(adapter, count=count, evaluation_planner=planner)
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    assert len(requested) == 8 + 3 * count


@ADAPTERS
@pytest.mark.parametrize(
    "ratio, evaluations, options",
    [
        (1.0, 32, {}),
        (0.5, 20, {"partial": True}),
        (0.5, 20, {"feedback_builder": ComparatorWorstFallback()}),
        (0.5, 20, {"feedback_builder": NoFeedback()}),
        (0.5, 20, {"training_set": ArchiveObjectiveSet}),
        (0.5, 32, {"evaluation_planner": EvaluateAll()}),
    ],
    ids=("all", "partial", "fallback", "no_feedback", "objectives", "planner"),
)
def test_the_advised_ways_give_the_algorithm_what_it_needs(
    checked_runtime: Any, adapter: Any, ratio: float, evaluations: int, options: dict
) -> None:
    root, requested = _adapted(adapter, ratio, **options)
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    assert len(requested) == evaluations


def test_a_lower_ratio_during_a_run_is_refused() -> None:
    root, _ = _adapted(_deap, 1.0)
    with root.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(SetParameter("strategy", "evaluation_ratio", 0.5))
        with pytest.raises(ReplacementRejectedError, match="every candidate"):
            runtime.step()


def test_a_lower_ratio_stops_before_an_open_number_of_candidates() -> None:
    root, requested = _adapted(_pymoo, 1.0)
    with root.create_runtime(seed=0) as runtime:
        runtime.step()
        runtime.step()
        evaluated = len(requested)
        runtime.request(SetParameter("strategy", "evaluation_ratio", 0.5))
        with pytest.raises(ConfigurationError, match="every candidate"):
            runtime.run()
    assert len(requested) == evaluated


@ADAPTERS
def test_missing_rows_are_refused_before_the_candidates_are_evaluated(
    adapter: Any,
) -> None:
    root, requested = _adapted(adapter, manager=_Forwarding)
    with (
        root.create_runtime(seed=0) as runtime,
        pytest.raises(ConfigurationError, match="every candidate"),
    ):
        runtime.run()
    assert len(requested) == 8


@ADAPTERS
def test_a_budget_too_small_for_every_row_ends_the_run(adapter: Any) -> None:
    root, requested = _adapted(adapter, 1.0, hard_max_fe=20)
    with root.create_runtime(seed=0) as runtime:
        runtime.run()
    assert len(requested) == 16

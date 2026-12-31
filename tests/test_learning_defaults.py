"""Default constrained learning, computed constraints, and small fixes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, cast

import numpy as np
import pytest
from _support.component_fakes import archive_from_rows
from _support.learning_fixtures import archive_with_columns
from _support.surrogate_integration import MixedEncoder
from _support.transform_probes import ProbeSurrogate

from saealib import (
    GA,
    Algorithm,
    ConfigurationError,
    ConstraintObjectiveSet,
    EqualityConstraint,
    FeasibilityClassificationSet,
    GenerationBasedStrategy,
    GenomeGA,
    GenomeInitializer,
    GlobalSurrogateManager,
    GradientRepair,
    IndividualBasedStrategy,
    InequalityConstraint,
    KNNConstraintObjectiveSet,
    LHSInitializer,
    LocalSurrogateManager,
    LOOAccuracyEvaluator,
    MutationPolynomial,
    Optimizer,
    OrderCrossover,
    PointwiseAcquisition,
    PreSelectionStrategy,
    Problem,
    SequentialSelection,
    SerialEvaluator,
    SwapMutation,
    TournamentSelection,
    TruncationSelection,
    ValidationError,
    max_fe,
    maximize,
    minimize,
    standalone,
)
from saealib.acquisition import MeanPrediction
from saealib.crossover import PymooCrossover
from saealib.diagnostics import Severity
from saealib.execution.preparation import preparation_diagnostics
from saealib.repair import repair_candidates
from saealib.space import PermutationSpace
from saealib.strategies.direct import DirectStrategy
from saealib.surrogate import (
    AllRows,
    ArchiveObjectiveSet,
    CompositeSurrogateManager,
    Data,
    NearestRows,
    PerCandidate,
    PredictionChannel,
    RegressionSurrogate,
    RowSelector,
    Shared,
    SingleSurrogateManager,
    SurrogateManager,
    SurrogatePrediction,
)
from saealib.transforms import BoundsScaling, StandardScaling
from saealib.variables import (
    CategoricalVariable,
    ContinuousVariable,
    IntegerVariable,
)

FIT_COLUMNS: list[int] = []
FIT_INPUTS: list[np.ndarray] = []
BATCH_DTYPES: list[np.dtype[Any]] = []


class RecordingModel(RegressionSurrogate):
    default_transform: ClassVar = {"x": None, "f": None}

    def __init__(
        self,
        *,
        check: Callable[[Any], Any] | None = None,
        fail_fit: bool = False,
    ) -> None:
        self.check = check
        self.fail_fit = fail_fit
        self.columns = 0
        self.mean = np.zeros((1, 1))

    def check_fit(self, data: Any) -> Any:
        if self.check is not None:
            return self.check(data)
        return True

    def fit(self, train_x: Any, train_y: Any) -> None:
        FIT_INPUTS.append(np.array(train_x, copy=True))
        if self.fail_fit:
            raise RuntimeError("surrogate fit failed")
        values = np.asarray(train_y, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        self.columns = values.shape[1]
        self.mean = values.mean(axis=0, keepdims=True)
        FIT_COLUMNS.append(self.columns)

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(value=np.tile(self.mean, (rows, 1)))


class ZeroModel(RegressionSurrogate):
    default_transform: ClassVar = {"x": None, "f": None}

    def __init__(self) -> None:
        self.columns = 0

    def fit(self, train_x: Any, train_y: Any) -> None:
        values = np.asarray(train_y, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        self.columns = values.shape[1]

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(np.zeros((rows, self.columns)))


class ConstraintReader(PointwiseAcquisition):
    reads = ("constraint",)
    requires_uncertainty = False
    channel = "constraint"

    def compute_reference(self, archive: Any, rng: Any = None) -> Any:
        del archive, rng
        return None

    def score(
        self, prediction: Any, reference: Any = None, rng: Any = None
    ) -> np.ndarray:
        del reference, rng
        return -prediction.channels["constraint"].value[:, 0]


class ConstraintRecorder(PointwiseAcquisition):
    reads = ("constraint",)
    requires_uncertainty = False
    channel = "constraint"

    def __init__(self) -> None:
        self.values: list[np.ndarray] = []

    def compute_reference(self, archive: Any, rng: Any = None) -> Any:
        del archive, rng
        return None

    def score(
        self, prediction: Any, reference: Any = None, rng: Any = None
    ) -> np.ndarray:
        del reference, rng
        values = np.array(prediction.channels["constraint"].value, copy=True)
        self.values.append(values)
        return -values[:, 0]


class FixedCandidates(Algorithm):
    def __init__(self, rows: Any) -> None:
        self.rows = np.asarray(rows, dtype=float)

    def ask(
        self,
        population: Any,
        archive: Any,
        *,
        n_offspring: Any,
        comparator: Any,
    ) -> Any:
        del archive, n_offspring, comparator
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": self.rows.copy()})
        return candidates

    def tell(
        self,
        population: Any,
        offspring: Any,
        feedback: Any,
        *,
        comparator: Any,
    ) -> None:
        del feedback, comparator
        keep = offspring.extract(
            np.arange(min(len(population), len(offspring)), dtype=np.intp)
        )
        population._replace_from_population(
            keep, np.arange(len(keep), dtype=np.intp), preserve_ids=True
        )


def _constrained_problem(*, maximize_objective: bool = False) -> Problem:
    direction = np.array([1.0 if maximize_objective else -1.0])

    def objective(x: Any) -> float:
        value = float(np.sum(np.asarray(x, dtype=float) ** 2))
        return value if maximize_objective else -value

    return Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=direction,
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )


def _archive(x: np.ndarray, f: np.ndarray, g: np.ndarray) -> Any:
    return archive_from_rows(x, f=f, g=g)


def _warning_codes(root: Any, problem: Problem, code: str) -> list[Any]:
    _, diagnostics = preparation_diagnostics(root, problem)
    return [
        item
        for item in diagnostics
        if item.code == code and item.severity is Severity.WARNING
    ]


def _error_codes(root: Any, problem: Problem, code: str) -> list[Any]:
    _, diagnostics = preparation_diagnostics(root, problem)
    return [
        item
        for item in diagnostics
        if item.code == code and item.severity is Severity.ERROR
    ]


def _manager_optimizer(problem: Problem, manager: Any) -> Optimizer:
    return Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5, surrogate_manager=manager),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )


@pytest.mark.parametrize(
    "entry",
    ["minimize", "maximize", "optimizer", "runtime"],
)
def test_default_constrained_learning_includes_objective_and_constraints(
    entry: str, checked_runtime: Any
) -> None:
    FIT_COLUMNS.clear()
    problem = _constrained_problem(maximize_objective=entry == "maximize")
    if entry == "minimize":
        minimize(
            problem,
            surrogate=RecordingModel(),
            max_fe=30,
            seed=0,
            verbose=False,
        )
    elif entry == "maximize":
        maximize(
            problem,
            surrogate=RecordingModel(),
            max_fe=30,
            seed=0,
            verbose=False,
        )
    elif entry == "optimizer":
        optimizer = Optimizer(
            problem,
            surrogate=RecordingModel(),
            initializer=LHSInitializer(6, 6),
            termination=max_fe(30),
        )
        with checked_runtime(optimizer, seed=0) as runtime:
            runtime.run()
    else:
        strategy = IndividualBasedStrategy(0.5)
        optimizer = Optimizer(
            problem,
            strategy=strategy,
            surrogate=RecordingModel(),
            initializer=LHSInitializer(6, 6),
            termination=max_fe(30),
        )
        with checked_runtime(optimizer, seed=0) as runtime:
            runtime.run()
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {2}


def test_default_manager_configuration_uses_constraint_targets_on_main_rows(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        initializer=LHSInitializer(6, 6),
        termination=max_fe(8),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        manager = runtime.optimizer.strategy.surrogate_manager
        assert isinstance(manager, LocalSurrogateManager)
        assert manager.targets == ["f", "g"]
        assert isinstance(manager.rows, NearestRows)
        assert isinstance(manager.fit_scope, PerCandidate)
        assert not isinstance(manager.rows, type(None))


def test_default_manager_learns_only_main_archive_rows(checked_runtime: Any) -> None:
    problem = _constrained_problem()

    class AlternatingRows(Algorithm):
        inner_rows = np.array([[1.5, 1.5], [-1.5, -1.5], [1.5, -1.5], [-1.5, 1.5]])
        final_rows = np.array([[0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5]])

        def __init__(self) -> None:
            self.calls = 0

        def ask(
            self,
            population: Any,
            archive: Any,
            *,
            n_offspring: Any,
            comparator: Any,
        ) -> Any:
            del archive, n_offspring, comparator
            self.calls += 1
            rows = self.inner_rows if self.calls <= 2 else self.final_rows
            candidates = population.empty_like(capacity=len(rows))
            candidates.extend({"x": rows.copy()})
            return candidates

        def tell(
            self,
            population: Any,
            offspring: Any,
            feedback: Any,
            *,
            comparator: Any,
        ) -> None:
            del feedback, comparator
            keep = offspring.extract(np.arange(len(offspring), dtype=np.intp))
            population.clear()
            population._extend_internal(keep, preserve_ids=True)

    FIT_INPUTS.clear()
    strategy = GenerationBasedStrategy(2, algorithm=AlternatingRows())
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        surrogate=RecordingModel(),
        initializer=LHSInitializer(4, 4),
        termination=max_fe(8),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        result = runtime.run()
    main_x = np.asarray(result.archive.x)
    assert FIT_INPUTS
    assert all(
        any(np.allclose(row, main_row) for main_row in main_x)
        for fitted in FIT_INPUTS
        for row in fitted
    )
    assert not any(
        np.allclose(row, inner)
        for fitted in FIT_INPUTS
        for row in fitted
        for inner in AlternatingRows.inner_rows
    )
    assert any(
        np.allclose(row, final_row)
        for final_row in AlternatingRows.final_rows
        for row in main_x
    )


def test_default_unconstrained_learning_stays_objective_only(
    checked_runtime: Any,
) -> None:
    FIT_COLUMNS.clear()
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    optimizer = Optimizer(
        problem,
        surrogate=RecordingModel(),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(8),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {1}


def test_explicit_objective_only_manager_is_honored_and_warns(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    manager = SingleSurrogateManager(RecordingModel(), targets=["f"], rows=AllRows())
    optimizer = _manager_optimizer(problem, manager)
    warnings = _warning_codes(optimizer, problem, "constraints_not_learned")
    assert len(warnings) == 1
    assert warnings[0].path is not None
    assert "constraints" in warnings[0].message
    FIT_COLUMNS.clear()
    with checked_runtime(optimizer, seed=0) as runtime:
        strategy = runtime.optimizer.strategy
        assert strategy is not None
        manager_used = strategy.surrogate_manager
        assert manager_used is not None
        assert manager_used.targets == ["f"]
        runtime.run()
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {1}


def test_explicit_objective_training_set_manager_warns_about_constraints() -> None:
    problem = _constrained_problem()
    manager = GlobalSurrogateManager(RecordingModel(), ArchiveObjectiveSet())
    optimizer = _manager_optimizer(problem, manager)
    assert len(_warning_codes(optimizer, problem, "constraints_not_learned")) == 1


def test_explicit_constraint_targets_do_not_warn() -> None:
    problem = _constrained_problem()
    manager = SingleSurrogateManager(
        RecordingModel(), targets=["f", "g"], rows=AllRows()
    )
    optimizer = _manager_optimizer(problem, manager)
    assert _warning_codes(optimizer, problem, "constraints_not_learned") == []
    assert _error_codes(optimizer, problem, "check_fit_refused") == []


def test_constraint_learning_warning_understands_declared_prediction_kinds() -> None:
    problem = _constrained_problem()

    def stated(predicts: Any) -> Any:
        def fit(self: Any, archive: Any, **options: Any) -> None:
            del self, archive, options

        def predict(self: Any, candidates_x: Any, archive: Any, **options: Any) -> Any:
            del self, archive, options
            return SurrogatePrediction.objective(value=np.zeros((len(candidates_x), 1)))

        cls = type(
            "StatedManager",
            (SurrogateManager,),
            {
                "predicts": predicts,
                "provides_uncertainty": False,
                "fit": fit,
                "predict": predict,
            },
        )
        return cls()

    def codes(manager: Any) -> list[Any]:
        optimizer = _manager_optimizer(problem, manager)
        return _warning_codes(optimizer, problem, "constraints_not_learned")

    assert codes(stated("constraint")) == []
    assert codes(stated("training_set")) == []
    assert codes(stated({"objective": "objective", "constraint": "constraint"})) == []
    assert len(codes(stated("objective"))) == 1
    assert len(codes(stated({"objective": "objective"}))) == 1
    assert codes(stated({"objective": "unknown"})) == []

    class UnreadableManager(SurrogateManager):
        provides_uncertainty = False

        def fit(self, archive: Any, **options: Any) -> None:
            del archive, options

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            del archive, options
            return SurrogatePrediction.objective(value=np.zeros((len(candidates_x), 1)))

        @property
        def predicts(self) -> Any:  # ty: ignore[incompatible-property-override]
            raise RuntimeError("predicts lookup failed")

    assert codes(UnreadableManager()) == []

    objective_manager = GlobalSurrogateManager(RecordingModel(), ArchiveObjectiveSet())
    assert len(codes(CompositeSurrogateManager({"objective": objective_manager}))) == 1
    assert (
        codes(
            CompositeSurrogateManager(
                {
                    "objective": objective_manager,
                    "constraint": SingleSurrogateManager(
                        RecordingModel(), targets=["g"], rows=AllRows()
                    ),
                }
            )
        )
        == []
    )

    class UnreadableChild(SurrogateManager):
        provides_uncertainty = False

        def fit(self, archive: Any, **options: Any) -> None:
            del archive, options

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            del archive, options
            return SurrogatePrediction.objective(value=np.zeros((len(candidates_x), 1)))

        @property
        def predicts(self) -> Any:  # ty: ignore[incompatible-property-override]
            raise RuntimeError("child predicts lookup failed")

    assert codes(CompositeSurrogateManager({"objective": UnreadableChild()})) == []


def test_learned_only_constraint_channel_is_combined_with_computed_constraints() -> (
    None
):
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(-x[0])),
            EqualityConstraint(lambda x: float(x[0] - x[1]), computed=True),
        ],
    )

    class LearnedOnlyManager(SurrogateManager):
        predicts = cast(Any, {"objective": "objective", "constraint": "constraint"})
        provides_uncertainty = True

        def fit(self, archive: Any, **options: Any) -> None:
            del archive, options

        def _predict(
            self,
            xs: Any,
            archive: Any,
            refit: Any,
            population: Any,
            comparator: Any,
            encoder: Any,
        ) -> SurrogatePrediction:
            del archive, refit, population, comparator, encoder
            rows = len(np.atleast_2d(xs))
            return SurrogatePrediction(
                channels={
                    "constraint": PredictionChannel(
                        value=np.full((rows, 1), 7.0),
                        std=np.full((rows, 1), 2.0),
                        covariance=np.ones((rows, 1, 1)),
                        samples=np.ones((rows, 1)),
                        kind="constraint",
                    )
                }
            )

    query = np.array([[0.5, 0.25], [1.25, 1.0]])
    manager = LearnedOnlyManager()
    with standalone(manager, problem=problem, rng=np.random.default_rng(24)) as bound:
        prediction = bound.predict(query, None, refit=False)
    channel = prediction.channels["constraint"]
    np.testing.assert_array_equal(channel.value[:, 0], [7.0, 7.0])
    np.testing.assert_allclose(channel.value[:, 1], [0.25, 0.25])
    assert channel.std is not None
    np.testing.assert_array_equal(channel.std[:, 0], [2.0, 2.0])
    np.testing.assert_array_equal(channel.std[:, 1], [0.0, 0.0])
    assert channel.covariance is None
    assert channel.samples is None


def test_computed_constraint_validation_requires_a_function() -> None:
    with pytest.raises(ValidationError, match="computed"):
        InequalityConstraint(cast(Any, None), computed=True)
    with pytest.raises(ValidationError, match="computed"):
        EqualityConstraint(cast(Any, None), computed=True)
    with pytest.raises(ValidationError, match="computed"):
        InequalityConstraint(lambda x: 0.0, computed=cast(Any, "yes"))
    assert InequalityConstraint(lambda x: 0.0).computed is False
    assert EqualityConstraint(lambda x: 0.0, computed=True).computed is True


def test_computed_constraints_are_not_learned_but_fill_their_columns() -> None:
    calls: list[float] = []

    def equality(x: np.ndarray) -> float:
        calls.append(float(x[0]))
        return float(x[0] - x[1])

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(-x[0])),
            EqualityConstraint(equality, computed=True),
        ],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(
        x,
        f=np.sum(x**2, axis=1, keepdims=True),
        g=np.column_stack([-x[:, 0], x[:, 0] - x[:, 1]]),
    )
    model = ProbeSurrogate()
    manager = SingleSurrogateManager(
        model, targets=["f", "g"], rows=AllRows(), fit_scope=Shared()
    )
    query = np.array([[0.25, 0.5], [1.5, -1.0]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(0)):
        manager.fit(archive)
        prediction = manager.predict(query, archive, refit=False)
    assert model.fitted[-1][1].shape == (4, 2)
    assert len(calls) == len(query)
    constraint = prediction.channels["constraint"]
    assert constraint.value.shape == (2, 2)
    np.testing.assert_allclose(
        constraint.value[:, 1], [query[0, 0] - query[0, 1], query[1, 0] - query[1, 1]]
    )
    assert constraint.std is not None
    np.testing.assert_array_equal(constraint.std[:, 1], 0.0)


def test_all_constraints_computed_learns_only_objectives_and_keeps_channel() -> None:
    calls: list[float] = []

    def first(x: np.ndarray) -> float:
        calls.append(float(x[0]))
        return float(-x[0])

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(first, computed=True)],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(x, f=np.sum(x**2, axis=1, keepdims=True), g=(-x[:, :1]))
    model = ProbeSurrogate()
    manager = SingleSurrogateManager(
        model, targets=["f", "g"], rows=AllRows(), fit_scope=Shared()
    )
    query = np.array([[0.5, 0.25], [1.25, 1.0]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(1)):
        manager.fit(archive)
        prediction = manager.predict(query, archive, refit=False)
    assert model.fitted[-1][1].shape == (4, 1)
    assert len(calls) == len(query)
    np.testing.assert_allclose(
        prediction.channels["constraint"].value[:, 0], [-0.5, -1.25]
    )


def test_computed_constraint_prediction_does_not_charge_evaluations() -> None:
    calls: list[float] = []

    def constraint(x: np.ndarray) -> float:
        calls.append(float(x[0]))
        return float(1.0 - x[0] - x[1])

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(constraint, computed=True)],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(
        x,
        f=np.sum(x**2, axis=1, keepdims=True),
        g=np.column_stack([1.0 - x[:, 0] - x[:, 1]]),
    )
    manager = SingleSurrogateManager(
        RecordingModel(),
        targets=["f", "g"],
        rows=AllRows(),
        fit_scope=Shared(),
    )
    query = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.0]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(2)):
        assert manager.progress.fe == 0
        manager.fit(archive)
        manager.predict(query, archive, refit=False)
        assert manager.progress.fe == 0
    assert len(calls) == len(query)


def test_model_that_cannot_fit_constraints_falls_back_and_warns(
    checked_runtime: Any,
) -> None:
    def check(data: Any) -> Any:
        return True if len(data.targets) == 1 else "handles one target column"

    problem = _constrained_problem()
    manager = SingleSurrogateManager(
        RecordingModel(check=check),
        targets=["f", "g"],
        rows=NearestRows(4),
        fit_scope="candidate",
    )
    optimizer = _manager_optimizer(problem, manager)
    fallback = _warning_codes(optimizer, problem, "constraint_learning_fallback")
    assert len(fallback) == 1
    assert "objective values only" in fallback[0].message
    assert _error_codes(optimizer, problem, "check_fit_refused") == []
    FIT_COLUMNS.clear()
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {1}


def test_model_that_refuses_all_targets_is_still_a_preparation_error(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    manager = SingleSurrogateManager(
        RecordingModel(check=lambda data: "refuses every target"),
        targets=["f", "g"],
        rows=AllRows(),
    )
    optimizer = _manager_optimizer(problem, manager)
    assert len(_error_codes(optimizer, problem, "check_fit_refused")) == 1
    with (
        pytest.raises(ConfigurationError, match="refuses every target"),
        checked_runtime(optimizer, seed=0),
    ):
        pass


def test_surrogate_fit_exception_propagates(checked_runtime: Any) -> None:
    problem = _constrained_problem()
    manager = SingleSurrogateManager(
        RecordingModel(fail_fit=True),
        targets=["f", "g"],
        rows=AllRows(),
        fit_scope=Shared(),
    )
    optimizer = _manager_optimizer(problem, manager)
    with (
        pytest.raises(RuntimeError, match="surrogate fit failed"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()


class _LowestObjectiveRows(RowSelector):
    def __init__(self, k: int) -> None:
        self.k = k
        self.seen_f: list[np.ndarray] = []
        self.distances: Any = None

    def select(self, data: Data) -> np.ndarray:
        self.seen_f.append(np.array(data.f, copy=True))
        self.distances = data.distances
        order = np.argsort(data.f[:, 0], kind="stable")
        return order[: min(self.k, len(order))].astype(np.intp)


def test_row_selector_receives_objective_values() -> None:
    problem = _constrained_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.array([[4.0], [1.0], [3.0], [2.0]])
    g = np.array([[1.0], [0.0], [0.0], [-1.0]])
    archive = _archive(x, f=f, g=g)
    rows = _LowestObjectiveRows(2)
    model = RecordingModel()
    manager = SingleSurrogateManager(
        model, targets=["f"], rows=rows, fit_scope=Shared()
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(3)):
        manager.fit(archive)
    assert rows.seen_f
    np.testing.assert_array_equal(rows.seen_f[-1], f)
    assert manager.rows is rows
    assert rows.distances is not None
    assert rows.distances(np.array([[0.0, 0.0]])).shape == (1, 4)


def test_row_selector_f_aligns_with_selected_rows() -> None:
    problem = _constrained_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.array([[4.0], [1.0], [3.0], [2.0]])
    g = np.array([[1.0], [0.0], [0.0], [-1.0]])
    archive = _archive(x, f=f, g=g)
    seen_x: list[np.ndarray] = []
    seen_y: list[np.ndarray] = []

    class RecordingX(RegressionSurrogate):
        default_transform: ClassVar = {"x": None, "f": None}

        def fit(self, train_x: Any, train_y: Any) -> None:
            seen_x.append(np.array(train_x, copy=True))
            seen_y.append(np.array(train_y, copy=True))

        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(np.zeros((rows, 1)))

    manager = SingleSurrogateManager(
        RecordingX(),
        targets=["f"],
        rows=_LowestObjectiveRows(2),
        fit_scope=Shared(),
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(4)):
        manager.fit(archive)
    np.testing.assert_array_equal(seen_x[-1], x[[1, 3]])
    np.testing.assert_array_equal(seen_y[-1], f[[1, 3]])


class _DistanceRecorder(RowSelector):
    def __init__(self) -> None:
        self.seen: list[float] = []
        self.seen_f: list[np.ndarray] = []

    def select(self, data: Data) -> np.ndarray:
        points = np.asarray(data.candidates, dtype=float)
        self.seen.append(float(np.max(data.distances(points))))
        self.seen_f.append(np.array(data.f, copy=True))
        return np.arange(len(data.x), dtype=np.intp)


class _InnerRows(_DistanceRecorder):
    pass


class _OuterRows(_DistanceRecorder):
    def __init__(self, inner: _InnerRows) -> None:
        super().__init__()
        self.inner = inner

    def select(self, data: Data) -> np.ndarray:
        super().select(data)
        return self.inner.select(data)


def _expected_distance(
    rows: np.ndarray,
    points: np.ndarray,
    step: Any,
    bounds: tuple[np.ndarray, np.ndarray],
) -> float:
    shift, width = step.fit(rows, bounds if isinstance(step, BoundsScaling) else None)
    shifted_rows = (rows - shift) / width
    shifted_points = (points - shift) / width
    distances = np.linalg.norm(
        shifted_points[:, None, :] - shifted_rows[None, :, :], axis=2
    )
    return float(np.max(distances))


def test_nested_row_selectors_keep_their_own_x_and_f_transforms() -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1000.0],
    )
    x = np.array([[0.0, 0.0], [0.3, 200.0], [0.7, 800.0], [1.0, 1000.0]])
    f = np.sum(x**2, axis=1, keepdims=True)
    archive = archive_from_rows(x, f=f)
    query = np.array([[0.2, 250.0], [0.8, 700.0]])
    inner = _InnerRows().with_transform(x=BoundsScaling(), f=None)
    outer = _OuterRows(inner).with_transform(x=StandardScaling(), f=StandardScaling())
    manager = SingleSurrogateManager(
        RecordingModel(),
        targets=["f"],
        rows=outer,
        fit_scope="candidate",
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(5)):
        manager.predict(query, archive, refit=True)
    raw = _expected_distance(
        x,
        query,
        type(
            "Raw", (), {"fit": lambda self, values, bounds: (np.zeros(2), np.ones(2))}
        )(),
        (problem.lb, problem.ub),
    )
    expected_outer = _expected_distance(
        x, query, StandardScaling(), (problem.lb, problem.ub)
    )
    expected_inner = _expected_distance(
        x, query, BoundsScaling(), (problem.lb, problem.ub)
    )
    assert outer.seen and inner.seen
    assert outer.seen[0] == pytest.approx(expected_outer)
    assert inner.seen[0] == pytest.approx(expected_inner)
    assert outer.seen[0] > expected_inner
    assert outer.seen[0] < raw
    expected_f = (f - f.mean(axis=0)) / f.std(axis=0)
    np.testing.assert_allclose(outer.seen_f[-1], expected_f)
    np.testing.assert_array_equal(inner.seen_f[-1], f)

    optimizer = _manager_optimizer(problem, manager)
    _, diagnostics = preparation_diagnostics(optimizer, problem)
    selected = [
        item.message for item in diagnostics if item.code == "transform_selected"
    ]
    assert selected
    assert "rows.inner" in selected[0]
    assert "rows: x = StandardScaling()" in selected[0]
    assert "rows: f = StandardScaling()" in selected[0]


def test_continuous_ga_ignores_unused_typed_crossover_arities(
    checked_runtime: Any,
) -> None:
    pytest.importorskip("pymoo")
    from pymoo.operators.crossover.pcx import PCX

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0, -1.0],
        ub=[1.0, 1.0, 1.0],
    )
    algorithm = GA(
        PymooCrossover(PCX()),
        MutationPolynomial(eta=20.0),
        TournamentSelection(2),
        TruncationSelection(),
    )
    assert algorithm.crossover.n_children == 1
    assert algorithm.crossover.n_parents == 3
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(n_offspring=4, algorithm=algorithm),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(12),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        assert runtime.result().fe > 0


def test_mixed_ga_still_checks_active_typed_crossover_arities(
    checked_runtime: Any,
) -> None:
    pytest.importorskip("pymoo")
    from pymoo.operators.crossover.pcx import PCX

    problem = Problem(
        lambda x: float(np.asarray(x[0]) ** 2),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            ContinuousVariable(-1.0, 1.0),
            IntegerVariable(0, 4),
        ],
    )
    algorithm = GA(
        PymooCrossover(PCX()),
        MutationPolynomial(eta=20.0),
        TournamentSelection(2),
        TruncationSelection(),
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(n_offspring=4, algorithm=algorithm),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(12),
    )
    with (
        pytest.raises(ConfigurationError, match=r"integer_crossover\.n_children"),
        checked_runtime(optimizer, seed=0),
    ):
        pass


def test_integer_only_functions_receive_integer_x_and_mixed_receive_float(
    checked_runtime: Any,
) -> None:
    integer_dtypes: list[np.dtype[Any]] = []

    def integer_objective(x: np.ndarray) -> float:
        integer_dtypes.append(x.dtype)
        return float(np.sum(np.asarray(x) ** 2))

    def integer_constraint(x: np.ndarray) -> float:
        integer_dtypes.append(x.dtype)
        return float(x[0] - 1)

    integer_problem = Problem(
        integer_objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
        constraints=[InequalityConstraint(integer_constraint)],
    )
    np.testing.assert_array_equal(
        integer_problem.evaluate(np.array([1.0, -1.0])), [2.0]
    )
    integer_problem.evaluate_constraints(np.array([1.0, -1.0]))
    optimizer = Optimizer(
        integer_problem,
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert integer_dtypes
    assert all(np.issubdtype(dtype, np.integer) for dtype in integer_dtypes)

    mixed_dtypes: list[np.dtype[Any]] = []

    def mixed_objective(x: np.ndarray) -> float:
        mixed_dtypes.append(x.dtype)
        return float(np.sum(np.asarray(x) ** 2))

    def mixed_constraint(x: np.ndarray) -> float:
        mixed_dtypes.append(x.dtype)
        return float(x[0] - 1)

    mixed_problem = Problem(
        mixed_objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[ContinuousVariable(-2.0, 2.0), IntegerVariable(-2, 2)],
        constraints=[InequalityConstraint(mixed_constraint)],
    )
    optimizer = Optimizer(
        mixed_problem,
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert mixed_dtypes
    assert all(dtype == np.dtype(np.float64) for dtype in mixed_dtypes)


def test_integer_only_categorical_mix_keeps_float_x() -> None:
    dtypes: list[np.dtype[Any]] = []
    problem = Problem(
        lambda x: dtypes.append(x.dtype) or float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 2), CategoricalVariable([0, 1])],
    )
    Problem.evaluate(problem, np.array([1.0, 0.0]))
    assert dtypes == [np.dtype(np.float64)]


def test_batch_evaluation_receives_integer_payload_for_integer_only(
    checked_runtime: Any,
) -> None:
    class BatchRecorder(Problem):
        def evaluate_batch(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
            values = np.asarray(x)
            BATCH_DTYPES.append(values.dtype)
            f = np.sum(values.astype(float) ** 2, axis=1, keepdims=True)
            return f, np.zeros((len(values), 0))

    BATCH_DTYPES.clear()
    integer_problem = BatchRecorder(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
    )
    optimizer = Optimizer(
        integer_problem,
        initializer=LHSInitializer(4, 4),
        termination=max_fe(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert BATCH_DTYPES
    assert all(np.issubdtype(dtype, np.integer) for dtype in BATCH_DTYPES)

    BATCH_DTYPES.clear()
    mixed_problem = BatchRecorder(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[ContinuousVariable(-2.0, 2.0), IntegerVariable(-2, 2)],
    )
    optimizer = Optimizer(
        mixed_problem,
        initializer=LHSInitializer(4, 4),
        termination=max_fe(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert BATCH_DTYPES
    assert all(dtype == np.dtype(np.float64) for dtype in BATCH_DTYPES)


def test_constraint_training_sets_exclude_computed_columns() -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0])),
            EqualityConstraint(lambda x: float(x[1]), computed=True),
        ],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.sum(x**2, axis=1, keepdims=True)
    g = np.column_stack([100.0 + np.arange(4.0), -1000.0 - np.arange(4.0)])
    archive = _archive(x, f=f, g=g)

    all_rows = ConstraintObjectiveSet()
    with standalone(all_rows, problem=problem, rng=np.random.default_rng(10)) as bound:
        data = bound.build(archive, None)
    assert data.train_y.shape == (4, 1)
    np.testing.assert_array_equal(data.train_y[:, 0], g[:, 0])

    nearest = KNNConstraintObjectiveSet(2)
    with standalone(nearest, problem=problem, rng=np.random.default_rng(11)) as bound:
        data = bound.build(archive, None, candidate_x=np.zeros((1, 2)))
    assert data.train_y.shape == (2, 1)
    assert np.all(np.isin(data.train_y[:, 0], g[:, 0]))

    computed_only = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            EqualityConstraint(lambda x: float(x[0]), computed=True),
        ],
    )
    computed_archive = _archive(x, f=f, g=g[:, :1])
    for training_set in (ConstraintObjectiveSet(), KNNConstraintObjectiveSet(2)):
        with (
            standalone(
                training_set, problem=computed_only, rng=np.random.default_rng(12)
            ) as bound,
            pytest.raises(ValidationError, match="computed"),
        ):
            bound.build(computed_archive, None, candidate_x=np.zeros((1, 2)))

    classified_problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0])),
            EqualityConstraint(lambda x: float(x[1]), tolerance=0.0, computed=True),
        ],
    )
    classified_archive = _archive(
        x[:2],
        f=f[:2],
        g=np.array([[-1.0, 0.0], [-1.0, 1.0]]),
    )
    classification = FeasibilityClassificationSet()
    with standalone(
        classification, problem=classified_problem, rng=np.random.default_rng(13)
    ) as bound:
        data = bound.build(classified_archive, None)
    np.testing.assert_array_equal(data.train_y, [1.0, 0.0])


def test_fallback_with_computed_constraint_exposes_no_partial_prediction(
    checked_runtime: Any,
) -> None:
    computed_calls: list[float] = []

    def computed(x: Any) -> float:
        computed_calls.append(float(x[1]))
        return float(x[1])

    def check(data: Any) -> Any:
        return True if len(data.targets) == 1 else "handles one target column"

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0]), threshold=-1.0),
            InequalityConstraint(computed, computed=True),
        ],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(
        x,
        f=np.sum(x**2, axis=1, keepdims=True),
        g=np.column_stack([x[:, 0], x[:, 1]]),
    )
    manager = SingleSurrogateManager(
        RecordingModel(check=check),
        targets=["f", "g"],
        rows=AllRows(),
        fit_scope=Shared(),
    )
    query = np.array([[-2.0, 1.0], [-0.5, -1.0]])
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        standalone(manager, problem=problem, rng=np.random.default_rng(14)) as bound,
    ):
        bound.fit(archive)
        prediction = bound.predict(query, archive, refit=False)
    assert set(prediction.channels) == {"objective"}
    assert computed_calls == []

    reader_manager = SingleSurrogateManager(
        RecordingModel(check=check),
        targets=["f", "g"],
        rows=NearestRows(4),
        fit_scope="candidate",
    )
    strategy = IndividualBasedStrategy(
        0.5,
        surrogate_manager=reader_manager,
        acquisition=ConstraintReader(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    assert len(_error_codes(optimizer, problem, "missing_acquisition_channel")) == 1
    with (
        pytest.raises(ConfigurationError, match="constraint"),
        checked_runtime(optimizer, seed=0),
    ):
        pass


def test_fallback_does_not_rank_with_fabricated_constraint_values(
    checked_runtime: Any,
) -> None:
    def check(data: Any) -> Any:
        return True if len(data.targets) == 1 else "handles one target column"

    problem = Problem(
        lambda x: 0.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0]), threshold=-1.0),
            InequalityConstraint(lambda x: float(x[1]), computed=True),
        ],
    )
    manager = SingleSurrogateManager(
        RecordingModel(check=check),
        targets=["f", "g"],
        rows=AllRows(),
        fit_scope=Shared(),
    )
    infeasible = np.array([-0.5, 1.0])
    feasible_computed = np.array([-2.0, -1.0])
    strategy = PreSelectionStrategy(
        2,
        1,
        algorithm=FixedCandidates(np.array([infeasible, feasible_computed])),
        surrogate_manager=manager,
        acquisition=MeanPrediction(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=LHSInitializer(2, 2),
        termination=max_fe(3),
    )
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    archive_x = np.asarray(result.archive.x)
    assert any(np.allclose(row, infeasible) for row in archive_x)
    assert not any(np.allclose(row, feasible_computed) for row in archive_x)


def test_fallback_without_computed_reports_missing_constraint_channel(
    checked_runtime: Any,
) -> None:
    def check(data: Any) -> Any:
        return True if len(data.targets) == 1 else "handles one target column"

    problem = _constrained_problem()
    manager = SingleSurrogateManager(
        RecordingModel(check=check),
        targets=["f", "g"],
        rows=AllRows(),
    )
    strategy = IndividualBasedStrategy(
        0.5,
        surrogate_manager=manager,
        acquisition=ConstraintReader(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    assert len(_error_codes(optimizer, problem, "missing_acquisition_channel")) == 1
    with (
        pytest.raises(ConfigurationError, match="constraint"),
        checked_runtime(optimizer, seed=0),
    ):
        pass


def test_computed_constraint_uses_evaluation_adapter_payload() -> None:
    class DoublingAdapter:
        def transform(self, genomes: Any, request: Any) -> Any:
            del request
            return genomes.array * 2.0

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(-x[0])),
            InequalityConstraint(lambda x: float(x[0] - 1.0), computed=True),
        ],
        evaluation_adapter=DoublingAdapter(),
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    payload = x * 2.0
    archive = _archive(
        x,
        f=np.sum(payload**2, axis=1, keepdims=True),
        g=np.column_stack([-payload[:, 0], payload[:, 0] - 1.0]),
    )
    manager = SingleSurrogateManager(
        ProbeSurrogate(), targets=["f", "g"], rows=AllRows(), fit_scope=Shared()
    )
    query = np.array([[0.25, 0.25], [0.5, -0.5]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(15)):
        manager.fit(archive)
        prediction = manager.predict(query, archive, refit=False)
    result = SerialEvaluator().evaluate_batch(query, problem)
    np.testing.assert_allclose(
        prediction.channels["constraint"].value[:, 1], result.g[:, 1]
    )
    np.testing.assert_allclose(
        prediction.channels["constraint"].value[:, 1],
        query[:, 0] * 2.0 - 1.0,
    )


def test_computed_constraint_uses_original_x_for_encoded_and_non_vector_spaces(
    checked_runtime: Any,
) -> None:
    encoded_calls: list[tuple[float, ...]] = []

    def computed_mixed(x: Any) -> float:
        assert len(x) == 3
        encoded_calls.append(tuple(float(value) for value in x))
        return float(x[0] + x[2] - 0.5)

    mixed_problem = Problem(
        lambda x: float(x[0] + x[1]),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            ContinuousVariable(0.0, 1.0),
            IntegerVariable(0, 4),
            CategoricalVariable(["a", "b", "c"]),
        ],
        constraints=[
            InequalityConstraint(lambda x: float(x[0] - 0.2)),
            InequalityConstraint(computed_mixed, computed=True),
        ],
    )
    mixed_manager = SingleSurrogateManager(
        RecordingModel(),
        targets=["f", "g"],
        rows=NearestRows(4),
        fit_scope="candidate",
    )
    mixed_strategy = IndividualBasedStrategy(
        0.5,
        surrogate_manager=mixed_manager,
        feature_encoder=MixedEncoder(),
    )
    mixed_optimizer = Optimizer(
        mixed_problem,
        strategy=mixed_strategy,
        initializer=LHSInitializer(6, 6),
        termination=max_fe(12),
    )
    with checked_runtime(mixed_optimizer, seed=0) as runtime:
        mixed_result = runtime.run()
    assert encoded_calls
    assert len(encoded_calls) > mixed_result.fe

    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 2.0], [1.0, 1.0, 0.0]])
    archive = _archive(
        x,
        f=(x[:, 0] + x[:, 1])[:, None],
        g=np.column_stack([x[:, 0] - 0.2, x[:, 0] + x[:, 2] - 0.5]),
    )
    direct_manager = SingleSurrogateManager(
        RecordingModel(), targets=["f", "g"], rows=AllRows(), fit_scope=Shared()
    )
    with standalone(
        direct_manager, problem=mixed_problem, rng=np.random.default_rng(16)
    ) as bound:
        bound.fit(archive, feature_encoder=MixedEncoder())
        with pytest.raises(
            ConfigurationError,
            match="computed constraints cannot be evaluated from encoded",
        ):
            bound.predict(
                np.zeros((2, 5)),
                archive,
                refit=False,
                feature_encoder=MixedEncoder(),
            )

    permutation_calls: list[tuple[int, ...]] = []

    def computed_permutation(genome: Any) -> float:
        values = tuple(int(value) for value in np.asarray(genome))
        permutation_calls.append(values)
        return float(sum(values) - 6)

    space = PermutationSpace(4)
    permutation_problem = Problem(
        lambda genome: float(sum(genome)),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
        constraints=[
            InequalityConstraint(computed_permutation, computed=True),
        ],
    )
    permutation_manager = SingleSurrogateManager(
        ZeroModel(), targets=["f", "g"], rows=AllRows(), fit_scope=Shared()
    )
    permutation_strategy = IndividualBasedStrategy(
        1.0,
        algorithm=GenomeGA(
            OrderCrossover(),
            SwapMutation(),
            SequentialSelection(),
            TruncationSelection(),
        ),
        surrogate_manager=permutation_manager,
        acquisition=MeanPrediction(),
    )
    permutation_optimizer = Optimizer(
        permutation_problem,
        strategy=permutation_strategy,
        initializer=GenomeInitializer(4, 4),
        termination=max_fe(6),
    )
    with checked_runtime(permutation_optimizer, seed=0) as runtime:
        permutation_result = runtime.run()
    assert permutation_calls
    assert len(permutation_calls) > permutation_result.fe
    assert all(len(values) == 4 for values in permutation_calls)


def test_all_computed_constraints_supplied_by_objective_only_manager(
    checked_runtime: Any,
) -> None:
    calls: list[float] = []

    def constraint(x: Any) -> float:
        calls.append(float(x[0]))
        return float(x[0])

    problem = Problem(
        lambda x: 0.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(constraint, threshold=-1.0, computed=True),
        ],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(x, f=np.zeros((4, 1)), g=x[:, :1])
    manager = SingleSurrogateManager(
        ZeroModel(), targets=["f"], rows=AllRows(), fit_scope=Shared()
    )
    query = np.array([[-2.0, 0.0], [-0.5, 0.0]])
    calls.clear()
    with standalone(manager, problem=problem, rng=np.random.default_rng(21)):
        assert manager.progress.fe == 0
        manager.fit(archive)
        prediction = manager.predict(query, archive, refit=False)
        assert manager.progress.fe == 0
    assert set(prediction.channels) == {"objective", "constraint"}
    np.testing.assert_array_equal(
        prediction.channels["constraint"].value[:, 0], [-2.0, -0.5]
    )
    assert len(calls) == len(query)

    runtime_manager = SingleSurrogateManager(
        ZeroModel(), targets=["f"], rows=AllRows(), fit_scope=Shared()
    )
    strategy = PreSelectionStrategy(
        2,
        1,
        algorithm=FixedCandidates(np.array([[-0.5, 0.0], [-2.0, 0.0]])),
        surrogate_manager=runtime_manager,
        acquisition=MeanPrediction(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=LHSInitializer(2, 2),
        termination=max_fe(3),
    )
    calls.clear()
    with checked_runtime(optimizer, seed=0) as runtime:
        result = runtime.run()
    archive_x = np.asarray(result.archive.x)
    assert any(np.allclose(row, [-2.0, 0.0]) for row in archive_x)
    assert not any(np.allclose(row, [-0.5, 0.0]) for row in archive_x)
    assert result.fe == 3
    assert len(calls) > result.fe


def test_computed_constraint_uses_candidate_ids_from_runtime_request(
    checked_runtime: Any,
) -> None:
    class IdAdapter:
        def transform(self, genomes: Any, request: Any) -> Any:
            ids = np.asarray(request.candidate_ids, dtype=float).reshape(-1, 1)
            return genomes.array + ids

    problem = Problem(
        lambda x: float(x[0]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-100.0],
        ub=[100.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0]), computed=True),
        ],
        evaluation_adapter=IdAdapter(),
    )
    manager = SingleSurrogateManager(
        ZeroModel(), targets=["f"], rows=AllRows(), fit_scope=Shared()
    )
    recorder = ConstraintRecorder()
    strategy = PreSelectionStrategy(
        2,
        2,
        algorithm=FixedCandidates(np.array([[0.0], [10.0]])),
        surrogate_manager=manager,
        acquisition=recorder,
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=LHSInitializer(2, 2),
        termination=max_fe(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        result = runtime.run()
        values = np.array(runtime.optimizer.strategy.acquisition.values[-1])
    archive_x = np.asarray(result.archive.x)
    archive_g = np.asarray(result.archive.g)
    archive_ids = np.asarray(result.archive.get_array("id"))
    ids: list[int] = []
    for row in (0.0, 10.0):
        matches = np.flatnonzero(np.isclose(archive_x[:, 0], row))
        assert len(matches) == 1
        index = int(matches[0])
        ids.append(int(archive_ids[index]))
        assert archive_g[index, 0] == pytest.approx(row + ids[-1])
    assert set(ids) != {0, 1}
    np.testing.assert_allclose(values[:, 0], [0.0 + ids[0], 10.0 + ids[1]])


def test_local_accuracy_fit_excludes_computed_constraint_columns() -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0])),
            EqualityConstraint(lambda x: float(x[1]), computed=True),
        ],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(
        x,
        f=np.sum(x**2, axis=1, keepdims=True),
        g=np.column_stack([100.0 + np.arange(4.0), -100.0 - np.arange(4.0)]),
    )
    FIT_COLUMNS.clear()
    manager = LocalSurrogateManager(
        RecordingModel(),
        KNNConstraintObjectiveSet(3),
        LOOAccuracyEvaluator(),
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(22)):
        manager.fit(archive)
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {1}

    computed_only = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            EqualityConstraint(lambda x: float(x[0]), computed=True),
        ],
    )
    computed_archive = _archive(
        x,
        f=np.sum(x**2, axis=1, keepdims=True),
        g=x[:, :1],
    )
    refused = LocalSurrogateManager(
        RecordingModel(),
        KNNConstraintObjectiveSet(3),
        LOOAccuracyEvaluator(),
    )
    with (
        standalone(refused, problem=computed_only, rng=np.random.default_rng(23)),
        pytest.raises(ValidationError, match="computed"),
    ):
        refused.fit(computed_archive)


def test_gradient_repair_refuses_integer_only_problem(
    checked_runtime: Any,
) -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 4), IntegerVariable(0, 4)],
        constraints=[InequalityConstraint(lambda x: float(x[0] + x[1] - 1))],
    )
    optimizer = Optimizer(
        problem,
        repair=GradientRepair(max_iter=1),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    errors = _error_codes(optimizer, problem, "gradient_repair_integer_only")
    assert len(errors) == 1
    assert "integer-only" in errors[0].message
    assert "fractional perturbations" in errors[0].message
    with (
        pytest.raises(ConfigurationError, match="GradientRepair"),
        checked_runtime(optimizer, seed=0),
    ):
        pass
    unconstrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 4), IntegerVariable(0, 4)],
    )
    unconstrained_optimizer = Optimizer(
        unconstrained,
        repair=GradientRepair(max_iter=1),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    assert (
        len(
            _error_codes(
                unconstrained_optimizer, unconstrained, "gradient_repair_integer_only"
            )
        )
        == 1
    )
    with (
        pytest.raises(ConfigurationError, match="GradientRepair"),
        checked_runtime(unconstrained_optimizer, seed=0),
    ):
        pass
    with pytest.raises(ValidationError, match="GradientRepair"):
        repair_candidates(
            np.array([1.0, 1.0]),
            problem=problem,
            repair=GradientRepair(max_iter=1),
        )
    part = GradientRepair(max_iter=1)
    with (
        standalone(part, problem=problem, rng=np.random.default_rng(17)),
        pytest.raises(ValidationError, match="GradientRepair"),
    ):
        part.repair(
            np.array([1.0, 1.0]),
            constraints=problem.constraints,
            lb=problem.lb,
            ub=problem.ub,
        )


def test_gradient_repair_works_on_mixed_integer_and_continuous_problem(
    checked_runtime: Any,
) -> None:
    dtypes: list[np.dtype[Any]] = []

    def objective(x: Any) -> float:
        values = np.asarray(x)
        dtypes.append(values.dtype)
        return float(values[0] ** 2 + values[1] ** 2)

    def constraint(x: Any) -> float:
        values = np.asarray(x)
        dtypes.append(values.dtype)
        return float(values[0] + values[1] - 0.5)

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[ContinuousVariable(-2.0, 2.0), IntegerVariable(-2, 2)],
        constraints=[InequalityConstraint(constraint)],
    )
    part = GradientRepair(max_iter=2)
    optimizer = Optimizer(
        problem,
        repair=part,
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    assert _error_codes(optimizer, problem, "gradient_repair_integer_only") == []
    with checked_runtime(optimizer, seed=0) as runtime:
        result = runtime.run()
    assert result.fe > 0
    assert dtypes
    assert all(dtype == np.dtype(np.float64) for dtype in dtypes)
    direct = standalone(
        GradientRepair(max_iter=2), problem=problem, rng=np.random.default_rng(18)
    )
    with direct as bound:
        repaired = bound.repair(
            np.array([1.1, 1.0]),
            constraints=problem.constraints,
            lb=problem.lb,
            ub=problem.ub,
        )
    assert problem.evaluate_constraints(repaired)[0] <= 0.0
    rounded = repair_candidates(np.array([1.1, 1.0]), problem=problem, repair=part)
    assert problem.evaluate_constraints(rounded)[0] <= 0.0
    assert rounded[1] == pytest.approx(round(rounded[1]))


def test_row_selector_receives_multiobjective_and_filtered_objectives() -> None:
    problem = Problem(
        lambda x: np.asarray(
            [
                float(np.sum(np.asarray(x, dtype=float) ** 2)),
                float(np.sum((np.asarray(x, dtype=float) - 1.0) ** 2)),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.column_stack([np.sum(x**2, axis=1), np.sum((x - 1.0) ** 2, axis=1)])
    archive = archive_with_columns(x, f)

    class SecondObjectiveRows(RowSelector):
        def __init__(self) -> None:
            self.seen_f: list[np.ndarray] = []
            self.seen_x: list[np.ndarray] = []

        def select(self, data: Data) -> np.ndarray:
            self.seen_f.append(np.array(data.f, copy=True))
            self.seen_x.append(np.array(data.x, copy=True))
            return np.argsort(data.f[:, 1], kind="stable")[:2].astype(np.intp)

    seen_x: list[np.ndarray] = []
    seen_y: list[np.ndarray] = []

    class RecordingX(RegressionSurrogate):
        default_transform: ClassVar = {"x": None, "f": None}

        def fit(self, train_x: Any, train_y: Any) -> None:
            seen_x.append(np.array(train_x, copy=True))
            seen_y.append(np.array(train_y, copy=True))

        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(np.zeros((rows, self.columns)))

        @property
        def columns(self) -> int:
            return len(seen_y[-1]) if seen_y else 1

    rows = SecondObjectiveRows()
    manager = SingleSurrogateManager(
        RecordingX(), targets=["f"], rows=rows, fit_scope=Shared()
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(18)):
        manager.fit(archive)
    expected_order = np.argsort(f[:, 1], kind="stable")[:2]
    np.testing.assert_array_equal(rows.seen_f[-1], f)
    np.testing.assert_array_equal(rows.seen_x[-1], x)
    np.testing.assert_array_equal(seen_x[-1], x[expected_order])
    np.testing.assert_array_equal(seen_y[-1], f[expected_order])

    filtered_problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    filtered_f = np.array([[1.0], [np.nan], [3.0], [4.0]])
    filtered_archive = archive_from_rows(x, f=filtered_f)

    class FixedRowsWithRecords(RowSelector):
        def __init__(self) -> None:
            self.seen_x: list[np.ndarray] = []
            self.seen_f: list[np.ndarray] = []

        def select(self, data: Data) -> np.ndarray:
            self.seen_x.append(np.array(data.x, copy=True))
            self.seen_f.append(np.array(data.f, copy=True))
            return np.array([2, 0], dtype=np.intp)

    filtered_rows = FixedRowsWithRecords()
    filtered_x: list[np.ndarray] = []
    filtered_y: list[np.ndarray] = []

    class FilteredRecording(RegressionSurrogate):
        default_transform: ClassVar = {"x": None, "f": None}

        def fit(self, train_x: Any, train_y: Any) -> None:
            filtered_x.append(np.array(train_x, copy=True))
            filtered_y.append(np.array(train_y, copy=True))

        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(np.zeros((rows, 1)))

    filtered_manager = SingleSurrogateManager(
        FilteredRecording(),
        targets=["f"],
        rows=filtered_rows,
        fit_scope=Shared(),
    )
    with standalone(
        filtered_manager, problem=filtered_problem, rng=np.random.default_rng(19)
    ):
        filtered_manager.fit(filtered_archive)
    np.testing.assert_array_equal(filtered_rows.seen_x[-1], x[[0, 2, 3]])
    np.testing.assert_array_equal(
        filtered_rows.seen_f[-1], np.array([[1.0], [3.0], [4.0]])
    )
    np.testing.assert_array_equal(filtered_x[-1], x[[3, 0]])
    np.testing.assert_array_equal(filtered_y[-1], np.array([[4.0], [1.0]]))


def test_computed_equality_constraint_orders_candidates_by_exact_value(
    checked_runtime: Any,
) -> None:
    class FixedCandidates(Algorithm):
        def __init__(self, rows: np.ndarray) -> None:
            self.rows = np.asarray(rows, dtype=float)

        def ask(
            self,
            population: Any,
            archive: Any,
            *,
            n_offspring: Any,
            comparator: Any,
        ) -> Any:
            del archive, n_offspring, comparator
            candidates = population.empty_like(capacity=len(self.rows))
            candidates.extend({"x": self.rows.copy()})
            return candidates

        def tell(
            self,
            population: Any,
            offspring: Any,
            feedback: Any,
            *,
            comparator: Any,
        ) -> None:
            del feedback, comparator
            keep = offspring.extract(
                np.arange(min(len(population), len(offspring)), dtype=np.intp)
            )
            population._replace_from_population(
                keep, np.arange(len(keep), dtype=np.intp), preserve_ids=True
            )

    problem = Problem(
        lambda x: float(x[0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: -10.0),
            EqualityConstraint(lambda x: float(x[0]), tolerance=0.0, computed=True),
        ],
    )
    manager = SingleSurrogateManager(
        ZeroModel(), targets=["f", "g"], rows=AllRows(), fit_scope=Shared()
    )
    strategy = IndividualBasedStrategy(
        0.5,
        algorithm=FixedCandidates(np.array([[1.0, 0.0], [0.0, 0.0]])),
        surrogate_manager=manager,
        acquisition=MeanPrediction(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=LHSInitializer(2, 2),
        termination=max_fe(3),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        result = runtime.run()
    archive_x = np.asarray(result.archive.x)
    assert any(np.allclose(row, [0.0, 0.0]) for row in archive_x)
    assert not any(np.allclose(row, [1.0, 0.0]) for row in archive_x)

"""Default constrained learning, computed constraints, and small fixes."""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Callable
from typing import Any, ClassVar, cast

import numpy as np
import pytest
from _support.component_fakes import archive_from_rows
from _support.component_fixtures import FixedInitializer
from _support.surrogate_integration import MixedEncoder
from _support.transform_probes import ProbeSurrogate

from saealib import (
    Algorithm,
    ConfigurationError,
    EqualityConstraint,
    FeasibilityClassificationSet,
    GenerationBasedStrategy,
    GenomeGA,
    GenomeInitializer,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    InequalityConstraint,
    KNNObjectiveSet,
    LHSInitializer,
    LocalSurrogateManager,
    Optimizer,
    OrderCrossover,
    PointwiseAcquisition,
    PreSelectionStrategy,
    Problem,
    RBFSurrogate,
    ReplaceComponent,
    SequentialSelection,
    SerialEvaluator,
    SetParameter,
    SwapMutation,
    TruncationSelection,
    ValidationError,
    max_fe,
    maximize,
    minimize,
    product_combine,
    standalone,
)
from saealib.acquisition import (
    CompositeAcquisition,
    ExpectedImprovement,
    MeanPrediction,
    ProductOfFeasibility,
)
from saealib.diagnostics import Severity
from saealib.execution.preparation import preparation_diagnostics
from saealib.registry import to_spec
from saealib.space import PermutationSpace
from saealib.surrogate import (
    PerObjectiveSurrogate,
    PostFitSurrogate,
    PredictionChannel,
    RegressionSurrogate,
    SklearnGPRSurrogate,
    SklearnLGBMSurrogate,
    SurrogatePrediction,
)
from saealib.surrogate.fit_scope import (
    PerCandidate,
    Shared,
)
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    SingleSurrogateManager,
    SurrogateManager,
)
from saealib.surrogate.rbf_kernel import (
    CubicKernel,
    GaussianKernel,
    ThinPlateSplineKernel,
)
from saealib.surrogate.rows import (
    AllRows,
    NearestRows,
)
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    TrainingData,
    TrainingSet,
)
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


class ObjectiveOnlyModel(RegressionSurrogate):
    """Fit objective columns only and return them when asked for more."""

    default_transform: ClassVar = {"x": None, "f": None}
    widths: ClassVar[list[int]] = []
    inputs: ClassVar[list[np.ndarray]] = []

    def __init__(self) -> None:
        self.mean = np.zeros((1, 1))

    def fit(self, train_x: Any, train_y: Any) -> None:
        values = np.asarray(train_y, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        type(self).widths.append(values.shape[1])
        type(self).inputs.append(np.array(train_x, copy=True))
        self.mean = values[:, :1].mean(axis=0, keepdims=True)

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
    accepts = ("constraint",)
    channels = ("constraint",)
    requires_uncertainty = False

    def compute_reference(self, archive: Any, rng: Any = None) -> Any:
        del archive, rng
        return None

    def score(
        self, prediction: Any, reference: Any = None, rng: Any = None
    ) -> np.ndarray:
        del reference, rng
        return -prediction.channels["constraint"].value[:, 0]


class ConstraintRecorder(PointwiseAcquisition):
    accepts = ("constraint",)
    channels = ("constraint",)
    requires_uncertainty = False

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
    ) -> Any:
        del feedback, comparator
        keep = offspring.extract(
            np.arange(min(len(population), len(offspring)), dtype=np.intp)
        )
        population._replace_from_population(
            keep, np.arange(len(keep), dtype=np.intp), preserve_ids=True
        )
        return population


def _pickle_objective(x: Any) -> float:
    return -float(np.sum(np.asarray(x, dtype=float) ** 2))


def _pickle_constraint(x: Any) -> float:
    return float(1.0 - x[0] - x[1])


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


def test_set_parameter_rebuild_clears_default_manager_mark(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.step()
        runtime.step()
        manager = runtime.optimizer.strategy.surrogate_manager
        assert (
            to_spec(manager)
            .get("_registry_stage_metadata", {})
            .get("_default_surrogate_manager")
            is True
        )
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset"):
            runtime.request(SetParameter("strategy.surrogate_manager.rows", "k", 7))
        runtime.step()
        manager = runtime.optimizer.strategy.surrogate_manager
        assert manager.rows.k == 7
        assert "_default_surrogate_manager" not in to_spec(manager).get(
            "_registry_stage_metadata", {}
        )


def test_set_parameter_training_set_clears_default_manager_mark(
    checked_runtime: Any,
) -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.step()
        runtime.step()
        manager = runtime.optimizer.strategy.surrogate_manager
        assert (
            to_spec(manager)
            .get("_registry_stage_metadata", {})
            .get("_default_surrogate_manager")
            is True
        )
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset"):
            runtime.request(
                SetParameter(
                    "strategy.surrogate_manager.training_set", "n_neighbors", 7
                )
            )
        runtime.step()
        manager = runtime.optimizer.strategy.surrogate_manager
        assert manager.training_set.n_neighbors == 7
        assert "_default_surrogate_manager" not in to_spec(manager).get(
            "_registry_stage_metadata", {}
        )


def test_replacing_default_manager_fit_scope_clears_mark(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.step()
        runtime.step()
        manager = runtime.optimizer.strategy.surrogate_manager
        assert (
            to_spec(manager)
            .get("_registry_stage_metadata", {})
            .get("_default_surrogate_manager")
            is True
        )
        runtime.request(
            ReplaceComponent("strategy.surrogate_manager.fit_scope", PerCandidate())
        )
        runtime.step()
        manager = runtime.optimizer.strategy.surrogate_manager
        assert isinstance(manager.fit_scope, PerCandidate)
        assert "_default_surrogate_manager" not in to_spec(manager).get(
            "_registry_stage_metadata", {}
        )


def test_changing_only_default_manager_surrogate_keeps_mark(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.step()
        runtime.step()
        manager = runtime.optimizer.strategy.surrogate_manager
        assert (
            to_spec(manager)
            .get("_registry_stage_metadata", {})
            .get("_default_surrogate_manager")
            is True
        )
        runtime.request(
            SetParameter("strategy.surrogate_manager.surrogate", "alpha", 0.25)
        )
        runtime.step()
        manager = runtime.optimizer.strategy.surrogate_manager
        assert manager.surrogate.alpha == 0.25
        assert (
            to_spec(manager)
            .get("_registry_stage_metadata", {})
            .get("_default_surrogate_manager")
            is True
        )


def _strategy_for_default_fallback(name: str) -> Any:
    if name == "individual":
        return IndividualBasedStrategy(0.5)
    if name == "preselection":
        return PreSelectionStrategy(4, 2)
    return GenerationBasedStrategy(2)


@pytest.mark.parametrize("strategy_name", ["individual", "preselection", "generation"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_child_edit_before_or_after_fallback_keeps_library_targets(
    strategy_name: str, when: str, checked_runtime: Any
) -> None:
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=_strategy_for_default_fallback(strategy_name),
        surrogate=ObjectiveOnlyModel(),
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        if when == "after":
            with pytest.warns(RuntimeWarning, match="learning objective values only"):
                runtime.step()
                runtime.step()
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset"):
            runtime.request(SetParameter("strategy.surrogate_manager.rows", "k", 7))
        if when == "before":
            with pytest.warns(RuntimeWarning, match="learning objective values only"):
                runtime.run()
        else:
            runtime.run()
        result = runtime.optimizer.observation
        manager = runtime.optimizer.strategy.surrogate_manager
    assert result.fe == 24
    assert manager.rows.k == 7
    assert manager.targets == ["f", "g"]
    metadata = to_spec(manager).get("_registry_stage_metadata", {})
    assert "_default_surrogate_manager" not in metadata
    assert metadata.get("_default_surrogate_targets") is True


@pytest.mark.parametrize("target", ["rows", "fit_scope"])
def test_replacing_selection_after_fallback_keeps_library_targets(
    target: str, checked_runtime: Any
) -> None:
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=ObjectiveOnlyModel(),
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        with pytest.warns(RuntimeWarning, match="learning objective values only"):
            runtime.step()
            runtime.step()
        replacement = NearestRows(7) if target == "rows" else PerCandidate()
        runtime.request(
            ReplaceComponent(f"strategy.surrogate_manager.{target}", replacement)
        )
        runtime.run()
        result = runtime.optimizer.observation
        manager = runtime.optimizer.strategy.surrogate_manager
    assert result.fe == 24
    assert manager.targets == ["f", "g"]
    if target == "rows":
        assert manager.rows.k == 7
    metadata = to_spec(manager).get("_registry_stage_metadata", {})
    assert "_default_surrogate_manager" not in metadata
    assert metadata.get("_default_surrogate_targets") is True


def test_model_replacement_after_child_edit_keeps_library_targets(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=ObjectiveOnlyModel(),
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    FIT_COLUMNS.clear()
    with checked_runtime(optimizer, seed=1) as runtime:
        with pytest.warns(RuntimeWarning, match="learning objective values only"):
            runtime.step()
            runtime.step()
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset"):
            runtime.request(SetParameter("strategy.surrogate_manager.rows", "k", 7))
        runtime.request(
            ReplaceComponent("strategy.surrogate_manager.surrogate", RecordingModel())
        )
        runtime.run()
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {2}


def test_rewriting_library_targets_ends_constraint_fallback(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=ObjectiveOnlyModel(),
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    manager = optimizer.strategy.surrogate_manager
    assert manager.targets == ["f", "g"]
    manager.targets = ["f", "g"]
    metadata = to_spec(manager).get("_registry_stage_metadata", {})
    assert "_default_surrogate_targets" not in metadata
    with (
        warnings.catch_warnings(record=True) as caught,
        checked_runtime(optimizer, seed=1) as runtime,
    ):
        warnings.simplefilter("always")
        with pytest.raises(ValidationError, match="returned shape"):
            runtime.run()
    assert not any(
        "learning objective values only" in str(item.message) for item in caught
    )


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
        ) -> Any:
            del feedback, comparator
            keep = offspring.extract(np.arange(len(offspring), dtype=np.intp))
            population.clear()
            population._extend_internal(keep, preserve_ids=True)
            return population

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


def _constraints_not_learned_warnings(caught: list[Any]) -> list[Any]:
    return [
        item
        for item in caught
        if issubclass(item.category, RuntimeWarning)
        and "constraints_not_learned" in str(item.message)
    ]


@pytest.mark.parametrize("entry", ["minimize", "optimizer"])
def test_explicit_objective_only_manager_warns_once_at_runtime_creation(
    entry: str, checked_runtime: Any
) -> None:
    problem = _constrained_problem()
    manager = LocalSurrogateManager(RecordingModel(), KNNObjectiveSet(50))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if entry == "minimize":
            result = minimize(
                problem,
                surrogate=manager,
                max_fe=8,
                seed=0,
                verbose=False,
            )
        else:
            optimizer = Optimizer(
                problem,
                strategy=IndividualBasedStrategy(0.5, surrogate_manager=manager),
                initializer=LHSInitializer(4, 4),
                termination=max_fe(8),
            )
            with checked_runtime(optimizer, seed=0) as runtime:
                assert len(_constraints_not_learned_warnings(caught)) == 1
                result = runtime.run()
    assert result.fe > 0
    assert len(_constraints_not_learned_warnings(caught)) == 1


@pytest.mark.parametrize("entry", ["minimize", "optimizer"])
@pytest.mark.parametrize("surrogate", ["omitted", "bare_model"])
def test_default_learning_has_no_constraints_not_learned_warning(
    entry: str, surrogate: str, checked_runtime: Any
) -> None:
    problem = _constrained_problem()
    kwargs = {} if surrogate == "omitted" else {"surrogate": RecordingModel()}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if entry == "minimize":
            result = minimize(
                problem,
                max_fe=8,
                seed=0,
                verbose=False,
                **kwargs,
            )
        else:
            optimizer = Optimizer(
                problem,
                initializer=LHSInitializer(4, 4),
                termination=max_fe(8),
                **kwargs,
            )
            with checked_runtime(optimizer, seed=0) as runtime:
                result = runtime.run()
    assert result.fe > 0
    assert _constraints_not_learned_warnings(caught) == []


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
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RecordingModel(check=check),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    fallback = _warning_codes(optimizer, problem, "constraint_learning_fallback")
    assert len(fallback) == 1
    assert "objective values only" in fallback[0].message
    assert "LocalSurrogateManager(model)" in fallback[0].message
    assert "PerObjectiveSurrogate([...])" in fallback[0].message
    assert _error_codes(optimizer, problem, "check_fit_refused") == []
    FIT_COLUMNS.clear()
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {1}


@pytest.mark.parametrize("constraint_count", [1, 2])
def test_default_manager_refits_objective_when_model_returns_objective_columns(
    constraint_count: int, checked_runtime: Any
) -> None:
    ObjectiveOnlyModel.widths.clear()
    ObjectiveOnlyModel.inputs.clear()
    constraints = [
        InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))
        for _ in range(constraint_count)
    ]
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=ObjectiveOnlyModel(),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only") as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    messages = [
        str(item.message)
        for item in caught
        if "learning objective values only" in str(item.message)
    ]
    assert len(messages) == 1
    assert "LocalSurrogateManager(model)" in messages[0]
    assert "PerObjectiveSurrogate([...])" in messages[0]
    assert ObjectiveOnlyModel.widths[0] == 1 + constraint_count
    assert set(ObjectiveOnlyModel.widths[1:]) == {1}
    assert result.fe > 0


def test_default_manager_refits_on_rows_the_objective_alone_uses(
    checked_runtime: Any,
) -> None:
    ObjectiveOnlyModel.widths.clear()
    ObjectiveOnlyModel.inputs.clear()
    rows = np.array([[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])

    def constraint(x: Any) -> float:
        return float(x[0]) if float(x[0]) > 0.0 else float("inf")

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-3.0, -3.0],
        ub=[3.0, 3.0],
        constraints=[InequalityConstraint(constraint)],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=ObjectiveOnlyModel(),
        initializer=FixedInitializer(rows),
        termination=max_fe(7),
    )
    with (
        pytest.warns(RuntimeWarning) as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert any("learning objective values only" in str(item.message) for item in caught)
    assert ObjectiveOnlyModel.widths[:2] == [2, 1]
    assert ObjectiveOnlyModel.inputs[0].shape[0] == 2
    assert ObjectiveOnlyModel.inputs[1].shape[0] == 4


def test_replacing_model_after_constraint_fallback_learns_constraints_again(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=ObjectiveOnlyModel(),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    FIT_COLUMNS.clear()
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.step()
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.surrogate_manager.surrogate", RecordingModel())
        )
        runtime.run()
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {2}


def test_replacing_model_that_falls_back_warns_again(
    checked_runtime: Any,
) -> None:
    class OtherObjectiveOnlyModel(ObjectiveOnlyModel):
        pass

    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=ObjectiveOnlyModel(),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(optimizer, seed=0) as runtime:
            runtime.step()
            runtime.step()
            runtime.request(
                ReplaceComponent(
                    "strategy.surrogate_manager.surrogate", OtherObjectiveOnlyModel()
                )
            )
            runtime.run()
    messages = [
        str(item.message)
        for item in caught
        if "learning objective values only" in str(item.message)
    ]
    assert len(messages) == 2
    assert "ObjectiveOnlyModel" in messages[0]
    assert "OtherObjectiveOnlyModel" in messages[1]


def test_optimizer_can_be_pickled_after_constraint_fallback(
    checked_runtime: Any,
) -> None:
    problem = Problem(
        _pickle_objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(_pickle_constraint)],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=ObjectiveOnlyModel(),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
        restored = pickle.loads(pickle.dumps(runtime.optimizer))
    assert isinstance(restored, Optimizer)
    assert restored.strategy is not None


def test_default_manager_rejects_objective_columns_with_wrong_row_count(
    checked_runtime: Any,
) -> None:
    class WrongRowsModel(ObjectiveOnlyModel):
        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(value=np.ones((rows + 1, 1)))

    ObjectiveOnlyModel.widths.clear()
    ObjectiveOnlyModel.inputs.clear()
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=WrongRowsModel(),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with (
            pytest.raises(ValidationError, match="returned shape"),
            checked_runtime(optimizer, seed=0) as runtime,
        ):
            runtime.run()
    assert not any(
        "learning objective values only" in str(item.message)
        for item in caught
        if issubclass(item.category, RuntimeWarning)
    )
    assert ObjectiveOnlyModel.widths
    assert set(ObjectiveOnlyModel.widths) == {2}


def test_default_manager_rejects_other_prediction_shapes(
    checked_runtime: Any,
) -> None:
    class WrongShapeModel(ObjectiveOnlyModel):
        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(value=np.zeros((rows, 2)))

    constraints = [
        InequalityConstraint(lambda x: float(1.0 - x[0] - x[1])) for _ in range(2)
    ]
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=WrongShapeModel(),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    with (
        pytest.raises(ValidationError, match="returned shape"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()


@pytest.mark.parametrize("constraint_count", [1, 2])
def test_default_one_output_torch_falls_back_before_fitting_constraints(
    constraint_count: int, checked_runtime: Any
) -> None:
    torch = pytest.importorskip("torch")
    from saealib.surrogate import TorchSurrogate

    seen_targets: list[tuple[int, ...]] = []

    def loss(pred: Any, target: Any) -> Any:
        seen_targets.append(tuple(target.shape))
        return torch.nn.functional.mse_loss(pred, target)

    constraints = [
        InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))
        for _ in range(constraint_count)
    ]
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
    )
    model = TorchSurrogate(
        torch.nn.Sequential(torch.nn.Linear(2, 1)), loss_fn=loss, epochs=1
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=model,
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    with (
        pytest.warns(RuntimeWarning, match="LocalSurrogateManager\\(model\\)"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    assert seen_targets
    assert {shape[1] for shape in seen_targets} == {1}
    assert result.fe > 0


def test_default_torch_without_readable_output_layer_uses_shape_fallback(
    checked_runtime: Any,
) -> None:
    torch = pytest.importorskip("torch")
    from saealib.surrogate import TorchSurrogate

    class Functional(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))

        def forward(self, values: Any) -> Any:
            return (values * self.weight).sum(dim=1, keepdim=True)

    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=TorchSurrogate(Functional(), epochs=0),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    with (
        pytest.warns(
            RuntimeWarning, match="LocalSurrogateManager\\(model\\)"
        ) as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    assert any(
        "predict returned 1 objective columns" in str(item.message) for item in caught
    )
    assert result.fe > 0


@pytest.mark.parametrize("shape", ["registered_first", "sequential_mean"])
def test_default_torch_with_uncertain_output_width_uses_shape_fallback(
    shape: str, checked_runtime: Any
) -> None:
    torch = pytest.importorskip("torch")
    from saealib.surrogate import TorchSurrogate

    class ColumnMean(torch.nn.Module):
        def forward(self, values: Any) -> Any:
            return values.mean(dim=1, keepdim=True)

    class RegisteredFirst(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Linear(2, 1)
            self.body = torch.nn.Linear(2, 8)

        def forward(self, values: Any) -> Any:
            return self.head(values)

    if shape == "registered_first":
        module: Any = RegisteredFirst()
    else:
        module = torch.nn.Sequential(torch.nn.Linear(2, 8), ColumnMean())
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=TorchSurrogate(module, epochs=0),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only") as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    assert any("LocalSurrogateManager(model)" in str(item.message) for item in caught)
    assert result.fe > 0


def test_explicit_constraint_targets_keep_shape_error_with_advice(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    manager = SingleSurrogateManager(
        ObjectiveOnlyModel(), targets=["f", "g"], rows=AllRows()
    )
    optimizer = _manager_optimizer(problem, manager)
    with (
        pytest.raises(ValidationError, match="returned shape") as error,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert "LocalSurrogateManager(model)" in str(error.value)
    assert "PerObjectiveSurrogate([...])" in str(error.value)


def test_explicit_candidate_manager_keeps_shape_error_with_advice(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    manager = SingleSurrogateManager(
        ObjectiveOnlyModel(),
        targets=["f", "g"],
        rows=AllRows(),
        fit_scope="candidate",
    )
    optimizer = _manager_optimizer(problem, manager)
    with (
        pytest.raises(ValidationError, match="returned shape") as error,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert "LocalSurrogateManager(model)" in str(error.value)
    assert "PerObjectiveSurrogate([...])" in str(error.value)


def test_explicit_constraint_targets_refuse_a_model_that_cannot_fit_them(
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
    assert len(_error_codes(optimizer, problem, "check_fit_refused")) == 1
    assert _warning_codes(optimizer, problem, "constraint_learning_fallback") == []
    with (
        pytest.raises(ConfigurationError, match="handles one target column") as error,
        checked_runtime(optimizer, seed=0),
    ):
        pass
    assert "LocalSurrogateManager(model)" in str(error.value)
    assert "PerObjectiveSurrogate([...])" in str(error.value)


def test_default_manager_does_not_fall_back_when_objective_check_raises(
    checked_runtime: Any,
) -> None:
    def check(data: Any) -> Any:
        if len(data.targets) == 1:
            raise RuntimeError("objective check failed")
        return "handles one target column"

    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RecordingModel(check=check),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    assert _warning_codes(optimizer, problem, "constraint_learning_fallback") == []
    assert len(_error_codes(optimizer, problem, "check_fit_refused")) == 1
    with (
        pytest.raises(ConfigurationError, match="handles one target column"),
        checked_runtime(optimizer, seed=0),
    ):
        pass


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
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RecordingModel(check=check),
        initializer=LHSInitializer(2, 2),
        termination=max_fe(5),
    )
    assert len(_warning_codes(optimizer, problem, "constraint_learning_fallback")) == 1
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    assert len(computed_calls) == result.fe

    strategy = IndividualBasedStrategy(
        0.5,
        acquisition=ConstraintReader(),
    )
    reader_optimizer = Optimizer(
        problem,
        strategy=strategy,
        surrogate=RecordingModel(check=check),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    assert (
        len(_error_codes(reader_optimizer, problem, "missing_acquisition_channel")) == 1
    )
    with (
        pytest.raises(ConfigurationError, match="constraint"),
        checked_runtime(reader_optimizer, seed=0),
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
    infeasible = np.array([-0.5, 1.0])
    feasible_computed = np.array([-2.0, -1.0])
    strategy = PreSelectionStrategy(
        2,
        1,
        algorithm=FixedCandidates(np.array([infeasible, feasible_computed])),
        acquisition=MeanPrediction(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        surrogate=RecordingModel(check=check),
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
    strategy = IndividualBasedStrategy(
        0.5,
        acquisition=ConstraintReader(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        surrogate=RecordingModel(check=check),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )
    assert len(_warning_codes(optimizer, problem, "constraint_learning_fallback")) == 1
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
    np.testing.assert_array_equal(prediction.channels["constraint"].std, 0.0)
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


def test_computed_equality_constraint_orders_candidates_by_exact_value(
    checked_runtime: Any,
) -> None:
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


def test_learned_constraint_channel_without_std_keeps_computed_fill() -> None:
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

    class LearnedWithoutStd(SurrogateManager):
        predicts = cast(Any, {"objective": "objective", "constraint": "constraint"})
        provides_uncertainty = False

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
                        kind="constraint",
                    )
                }
            )

    query = np.array([[0.5, 0.25], [1.25, 1.0]])
    manager = LearnedWithoutStd()
    with standalone(manager, problem=problem, rng=np.random.default_rng(30)) as bound:
        prediction = bound.predict(query, None, refit=False)
    channel = prediction.channels["constraint"]
    np.testing.assert_array_equal(channel.value[:, 0], [7.0, 7.0])
    np.testing.assert_allclose(channel.value[:, 1], [0.25, 0.25])
    assert channel.std is None


def test_computed_constraint_skips_filling_without_candidates() -> None:
    calls: list[float] = []

    def computed(x: Any) -> float:
        calls.append(float(x[0]))
        return float(x[0] - x[1])

    problem = Problem(
        lambda x: 0.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[EqualityConstraint(computed, computed=True)],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(
        x,
        f=np.zeros((4, 1)),
        g=np.zeros((4, 1)),
    )
    manager = SingleSurrogateManager(
        ZeroModel(), targets=["f"], rows=AllRows(), fit_scope=Shared()
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(31)):
        manager.fit(archive)
        prediction = manager.predict(np.empty((0, 2)), archive, refit=False)
    assert set(prediction.channels) == {"objective"}
    assert prediction.value.shape == (0, 1)
    assert calls == []


def test_computed_constraint_leaves_mismatched_channel_rows_unchanged() -> None:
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

    class MismatchedRows(SurrogateManager):
        predicts = cast(Any, {"objective": "objective", "constraint": "constraint"})
        provides_uncertainty = False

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
            del xs, archive, refit, population, comparator, encoder
            return SurrogatePrediction(
                channels={
                    "objective": PredictionChannel(
                        value=np.zeros((1, 1)), kind="objective"
                    ),
                    "constraint": PredictionChannel(
                        value=np.array([[3.0]]), kind="constraint"
                    ),
                }
            )

    query = np.array([[0.25, 0.5], [1.5, -1.0]])
    manager = MismatchedRows()
    with standalone(manager, problem=problem, rng=np.random.default_rng(32)) as bound:
        prediction = bound.predict(query, None, refit=False)
    np.testing.assert_array_equal(
        prediction.channels["constraint"].value, np.array([[3.0]])
    )


def test_candidate_g_manager_with_only_computed_constraints_fills_exact_channel() -> (
    None
):
    calls: list[float] = []

    def computed(x: Any) -> float:
        calls.append(float(x[0]))
        return float(x[0] - x[1])

    problem = Problem(
        lambda x: 0.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[EqualityConstraint(computed, computed=True)],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(
        x,
        f=np.zeros((4, 1)),
        g=(x[:, 0] - x[:, 1])[:, None],
    )
    manager = SingleSurrogateManager(
        ZeroModel(), targets=["g"], rows=AllRows(), fit_scope="candidate"
    )
    query = np.array([[0.5, 0.25], [1.25, 1.0], [-0.5, 0.75]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(37)):
        prediction = manager.predict(query, archive, refit=True)
    np.testing.assert_allclose(
        prediction.channels["constraint"].value[:, 0], query[:, 0] - query[:, 1]
    )
    np.testing.assert_array_equal(prediction.channels["constraint"].std, 0.0)
    assert len(calls) == len(query)


def test_unknown_declarations_skip_constraint_warning() -> None:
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

    assert codes(stated("unknown")) == []
    assert codes(stated({"objective": "training_set"})) == []

    class UnreadableTrainingSet:
        @property
        def target_kind(self) -> str:
            raise RuntimeError("training set kind failed")

    class UnreadableSetManager(SurrogateManager):
        predicts = "objective"
        provides_uncertainty = False

        def __init__(self) -> None:
            self.training_set = UnreadableTrainingSet()

        def fit(self, archive: Any, **options: Any) -> None:
            del archive, options

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            del archive, options
            return SurrogatePrediction.objective(value=np.zeros((len(candidates_x), 1)))

    assert codes(UnreadableSetManager()) == []


def test_integer_only_computed_constraint_uses_adapter_output_unchanged() -> None:
    seen: list[Any] = []

    class LookupAdapter:
        def transform(self, genomes: Any, request: Any) -> Any:
            del request
            return [
                {"value": 0.25 + 0.2 * int(value)}
                for value in np.asarray(genomes.array)[:, 0]
            ]

    def computed(row: Any) -> float:
        seen.append(dict(row))
        return float(row["value"] - 0.5)

    problem = Problem(
        lambda row: float(row["value"]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 4)],
        constraints=[EqualityConstraint(computed, computed=True)],
        evaluation_adapter=LookupAdapter(),
    )
    x = np.array([[0.0], [4.0]])
    archive = _archive(
        x,
        f=np.array([[0.25], [1.05]]),
        g=np.array([[-0.25], [0.55]]),
    )
    manager = SingleSurrogateManager(
        ZeroModel(), targets=["f"], rows=AllRows(), fit_scope=Shared()
    )
    query = np.array([[1.0], [3.0]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(44)):
        manager.fit(archive)
        prediction = manager.predict(query, archive, refit=False)
    assert [list(item) for item in seen] == [["value"], ["value"]]
    np.testing.assert_allclose([item["value"] for item in seen], [0.45, 0.85])
    np.testing.assert_allclose(
        prediction.channels["constraint"].value[:, 0], [-0.05, 0.35]
    )
    np.testing.assert_array_equal(prediction.channels["constraint"].std, 0.0)


def test_all_infinite_constraint_targets_fall_back_for_the_default_manager(
    checked_runtime: Any,
) -> None:
    def constraint(x: Any) -> float:
        del x
        return float("inf")

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(constraint)],
    )
    FIT_COLUMNS.clear()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RecordingModel(),
        initializer=LHSInitializer(2, 2),
        termination=max_fe(6),
    )
    with (
        pytest.warns(RuntimeWarning, match="no finite values"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    assert result.fe > 0
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {1}

    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(
        x,
        f=np.sum(x**2, axis=1, keepdims=True),
        g=np.full((4, 1), np.inf),
    )
    explicit = SingleSurrogateManager(
        RecordingModel(), targets=["f", "g"], rows=AllRows(), fit_scope=Shared()
    )
    with (
        standalone(explicit, problem=problem, rng=np.random.default_rng(45)) as bound,
        pytest.raises(ValidationError, match="cannot be predicted"),
    ):
        bound.predict(np.array([[0.5, 0.5]]), archive, refit=True)


def test_targeted_learning_warns_when_infinite_constraint_rows_are_left_out() -> None:
    problem = _constrained_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.array([[4.0], [1.0], [3.0], [2.0]])
    g = np.array([[1.0], [np.inf], [2.0], [-np.inf]])
    archive = _archive(x, f=f, g=g)
    FIT_COLUMNS.clear()
    FIT_INPUTS.clear()
    manager = SingleSurrogateManager(
        RecordingModel(), targets=["f", "g"], rows=AllRows(), fit_scope=Shared()
    )
    with (
        pytest.warns(RuntimeWarning, match="rows were left out"),
        standalone(manager, problem=problem, rng=np.random.default_rng(46)) as bound,
    ):
        bound.fit(archive)
    assert FIT_INPUTS
    assert len(FIT_INPUTS[-1]) == 2
    assert set(FIT_COLUMNS) == {2}


def test_computed_constraint_zero_std_supports_product_of_feasibility(
    checked_runtime: Any,
) -> None:
    pytest.importorskip("sklearn")
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0] + x[1] - 0.5), computed=True),
        ],
    )
    manager = GlobalSurrogateManager(SklearnGPRSurrogate(), targets=["f", "g"])
    acquisition = CompositeAcquisition(
        {
            "objective": ExpectedImprovement(),
            "constraint": ProductOfFeasibility(),
        },
        combine_fn=product_combine,
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(
            0.5, surrogate_manager=manager, acquisition=acquisition
        ),
        initializer=LHSInitializer(4, 4),
        termination=max_fe(8),
    )
    assert _error_codes(optimizer, problem, "missing_acquisition_channel") == []
    with checked_runtime(optimizer, seed=0) as runtime:
        result = runtime.run()
    assert result.fe > 0


def test_classification_constraint_training_sets_signal_constraint_learning() -> None:
    problem = _constrained_problem()
    built_in = GlobalSurrogateManager(RecordingModel(), FeasibilityClassificationSet())
    assert (
        _warning_codes(
            _manager_optimizer(problem, built_in), problem, "constraints_not_learned"
        )
        == []
    )

    class ObjectiveOnlyScoreSet(TrainingSet):
        target_kind = "score"

        def build(
            self,
            archive: Any,
            population: Any,
            candidate_x: Any = None,
            *,
            comparator: Any = None,
            feature_encoder: Any = None,
        ) -> TrainingData:
            del population, candidate_x, comparator, feature_encoder
            return TrainingData(
                train_x=archive.get_array("x"),
                train_y=np.zeros((len(archive), 1)),
            )

    class ConstraintScoreSet(ObjectiveOnlyScoreSet):
        target_kind = "score"
        learns_constraints = True

        def build(
            self,
            archive: Any,
            population: Any,
            candidate_x: Any = None,
            *,
            comparator: Any = None,
            feature_encoder: Any = None,
        ) -> TrainingData:
            del population, candidate_x, comparator, feature_encoder
            labels = archive.get_array("g")[:, :1] <= 0.0
            return TrainingData(
                train_x=archive.get_array("x"),
                train_y=labels.astype(float),
            )

    objective_only = GlobalSurrogateManager(RecordingModel(), ObjectiveOnlyScoreSet())
    assert (
        len(
            _warning_codes(
                _manager_optimizer(problem, objective_only),
                problem,
                "constraints_not_learned",
            )
        )
        == 1
    )
    score_manager = GlobalSurrogateManager(RecordingModel(), ConstraintScoreSet())
    assert (
        _warning_codes(
            _manager_optimizer(problem, score_manager),
            problem,
            "constraints_not_learned",
        )
        == []
    )
    composite = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RecordingModel()),
            "constraint": score_manager,
        }
    )
    assert (
        _warning_codes(
            _manager_optimizer(problem, composite), problem, "constraints_not_learned"
        )
        == []
    )
    objective_composite = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RecordingModel()),
            "constraint": objective_only,
        }
    )
    assert (
        len(
            _warning_codes(
                _manager_optimizer(problem, objective_composite),
                problem,
                "constraints_not_learned",
            )
        )
        == 1
    )


def test_explicit_manager_with_default_settings_is_honored_and_warns(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    explicit = LocalSurrogateManager(
        RecordingModel(),
        KNNObjectiveSet(50),
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5, surrogate_manager=explicit),
        initializer=LHSInitializer(4, 4),
        termination=max_fe(24),
    )
    assert len(_warning_codes(optimizer, problem, "constraints_not_learned")) == 1
    assert _error_codes(optimizer, problem, "check_fit_refused") == []
    FIT_COLUMNS.clear()
    with checked_runtime(optimizer, seed=0) as runtime:
        live = runtime.optimizer.strategy.surrogate_manager
        assert isinstance(live, LocalSurrogateManager)
        assert getattr(live, "targets", None) is None
        assert isinstance(live.training_set, KNNObjectiveSet)
        result = runtime.run()
    assert result.fe > 0
    assert FIT_COLUMNS
    assert set(FIT_COLUMNS) == {1}


def test_default_manager_with_one_finite_constraint_row_learns_objective(
    checked_runtime: Any,
) -> None:
    rows = [[-2.0, 0.0], [-1.0, 0.0], [0.5, 0.0], [1.0, 0.0], [2.0, 0.0]]

    def constraint(x: Any) -> float:
        return float(1.0 - x[0]) if x[0] < -1.5 else float("inf")

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(constraint)],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel()),
        initializer=FixedInitializer(rows),
        termination=max_fe(8),
    )
    with (
        pytest.warns(RuntimeWarning, match="length_scale"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    assert result.fe > 0
    g_values = result.archive.get_array("g").ravel()
    assert any(np.isclose(value, 3.0) for value in g_values)
    assert np.any(np.isinf(g_values))


def test_default_manager_with_disjoint_constraints_learns_objective(
    checked_runtime: Any,
) -> None:
    rows = [[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]]

    def first(x: Any) -> float:
        return float(x[0]) if x[0] < 0.0 else float("inf")

    def second(x: Any) -> float:
        return float(-x[0]) if x[0] > 0.0 else float("inf")

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(first), InequalityConstraint(second)],
    )
    FIT_COLUMNS.clear()
    FIT_INPUTS.clear()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RecordingModel(),
        initializer=FixedInitializer(rows),
        termination=max_fe(6),
    )
    with (
        pytest.warns(RuntimeWarning, match="no rows have finite values"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    assert result.fe > 0
    assert FIT_COLUMNS and set(FIT_COLUMNS) == {1}
    assert FIT_INPUTS and len(FIT_INPUTS[-1]) == len(rows)


def test_default_manager_fit_error_is_not_hidden(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    failure = RuntimeError("surrogate fit failed")

    class FailingModel(RecordingModel):
        def fit(self, train_x: Any, train_y: Any) -> None:
            raise failure

    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=FailingModel(),
        initializer=FixedInitializer([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        termination=max_fe(6),
    )
    with (
        pytest.raises(RuntimeError) as raised,
        pytest.warns(RuntimeWarning) as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert raised.value is failure
    warning_text = " ".join(str(item.message) for item in caught)
    assert "LocalSurrogateManager(model)" in warning_text
    assert "PerObjectiveSurrogate([...])" in warning_text


def test_default_manager_fit_error_survives_warning_as_error(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    failure = RuntimeError("surrogate fit failed")

    class FailingModel(RecordingModel):
        def fit(self, train_x: Any, train_y: Any) -> None:
            raise failure

    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=FailingModel(),
        initializer=FixedInitializer([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        termination=max_fe(6),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with (
            pytest.raises(RuntimeError) as raised,
            checked_runtime(optimizer, seed=0) as runtime,
        ):
            runtime.run()
    assert raised.value is failure


def test_mixed_learned_and_computed_channel_without_std_keeps_learned_column() -> None:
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

    class MixedWithoutStd(SurrogateManager):
        predicts = cast(Any, {"objective": "objective", "constraint": "constraint"})
        provides_uncertainty = False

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
            values = np.column_stack([np.full(rows, 7.0), np.full(rows, 99.0)])
            return SurrogatePrediction(
                channels={
                    "constraint": PredictionChannel(
                        value=values,
                        kind="constraint",
                    )
                }
            )

    query = np.array([[0.5, 0.25], [1.25, 1.0]])
    manager = MixedWithoutStd()
    with standalone(manager, problem=problem, rng=np.random.default_rng(47)) as bound:
        prediction = bound.predict(query, None, refit=False)
    channel = prediction.channels["constraint"]
    np.testing.assert_array_equal(channel.value[:, 0], [7.0, 7.0])
    np.testing.assert_allclose(channel.value[:, 1], [0.25, 0.25])
    assert channel.std is None


def test_infinite_constraint_rows_kept_for_other_columns_warn_about_columns() -> None:
    problem = _constrained_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.array([[4.0], [1.0], [3.0], [2.0]])
    g = np.array([[1.0], [np.inf], [2.0], [-np.inf]])
    archive = _archive(x, f=f, g=g)
    FIT_INPUTS.clear()
    FIT_COLUMNS.clear()

    class IndependentRecording(RecordingModel):
        independent_outputs = True

    manager = SingleSurrogateManager(
        IndependentRecording(),
        targets=["f", "g"],
        rows=AllRows(),
        fit_scope=Shared(),
    )
    with (
        pytest.warns(RuntimeWarning, match="affected target columns") as caught,
        standalone(manager, problem=problem, rng=np.random.default_rng(48)) as bound,
    ):
        bound.fit(archive)
    messages = [str(item.message) for item in caught]
    assert all("left out of surrogate learning" not in message for message in messages)
    assert sorted(len(fitted) for fitted in FIT_INPUTS) == [2, 4]
    assert FIT_COLUMNS == [1, 1]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RBFSurrogate(CubicKernel()),
        lambda: RBFSurrogate(ThinPlateSplineKernel()),
        lambda: RBFSurrogate(GaussianKernel(), polynomial_degree=1),
    ],
    ids=["cubic", "thin_plate_spline", "polynomial_degree_1"],
)
@pytest.mark.parametrize("finite_rows", [0, 1, 2, 3])
def test_rbf_row_checks_follow_fit_conditions_and_fall_back(
    factory: Callable[[], Any], finite_rows: int, checked_runtime: Any
) -> None:
    rows = np.array(
        [
            [-2.0, -1.0, 0.5],
            [-1.0, 1.0, -0.5],
            [0.0, 0.0, 0.0],
            [1.0, -1.0, 0.5],
            [2.0, 1.0, -0.5],
            [3.0, 0.0, 1.0],
        ]
    )
    threshold = -2.0 + finite_rows - 0.5

    def constraint(x: Any) -> float:
        return float(x[0]) if float(x[0]) < threshold else float("inf")

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-3.0, -3.0, -3.0],
        ub=[3.0, 3.0, 3.0],
        constraints=[InequalityConstraint(constraint)],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=factory(),
        initializer=FixedInitializer(rows),
        termination=max_fe(7),
    )
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    assert result.fe > 0


def test_rbf_polynomial_degree_1_learns_constraints_with_enough_rows(
    checked_runtime: Any,
) -> None:
    rows = np.array(
        [
            [-2.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [2.0, 1.0, 1.0],
            [3.0, 0.0, 0.0],
        ]
    )

    def constraint(x: Any) -> float:
        return float(x[0]) if float(x[0]) < 1.5 else float("inf")

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-3.0, -3.0, -3.0],
        ub=[3.0, 3.0, 3.0],
        constraints=[InequalityConstraint(constraint)],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel(), polynomial_degree=1),
        initializer=FixedInitializer(rows),
        termination=max_fe(7),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(optimizer, seed=0) as runtime:
            result = runtime.run()
    assert result.fe > 0
    assert not any(
        "learning objective values only" in str(item.message)
        for item in caught
        if issubclass(item.category, RuntimeWarning)
    )


@pytest.mark.parametrize("finite_rows", [0, 1])
def test_lightgbm_falls_back_when_constraint_rows_are_below_its_minimum(
    finite_rows: int, checked_runtime: Any
) -> None:
    pytest.importorskip("lightgbm")
    rows = np.array([[-2.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])
    threshold = -2.0 + finite_rows - 0.5

    def constraint(x: Any) -> float:
        return float(x[0]) if float(x[0]) < threshold else float("inf")

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(constraint)],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=SklearnLGBMSurrogate(verbose=-1),
        initializer=FixedInitializer(rows),
        termination=max_fe(4),
    )
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        result = runtime.run()
    assert result.fe > 0


def test_lightgbm_learns_constraints_with_two_rows(checked_runtime: Any) -> None:
    pytest.importorskip("lightgbm")
    rows = np.array([[-2.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])

    def constraint(x: Any) -> float:
        return float(x[0]) if float(x[0]) < -0.5 else float("inf")

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(constraint)],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=SklearnLGBMSurrogate(verbose=-1),
        initializer=FixedInitializer(rows),
        termination=max_fe(4),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(optimizer, seed=0) as runtime:
            result = runtime.run()
    assert result.fe > 0
    assert not any(
        "learning objective values only" in str(item.message)
        for item in caught
        if issubclass(item.category, RuntimeWarning)
    )


def test_wrappers_delegate_row_checks_to_their_children() -> None:
    rows = np.array([[-2.0, -1.0], [-1.0, 1.0], [0.0, 0.0]])
    for model in (
        PostFitSurrogate(RBFSurrogate(CubicKernel())),
        PerObjectiveSurrogate(
            [RBFSurrogate(CubicKernel()), RBFSurrogate(GaussianKernel())]
        ),
    ):
        answer = model._check_training_rows(rows[:1], 2)
        assert isinstance(answer, str) and "polynomial_degree=1" in answer


def test_row_checks_use_only_the_rows_the_fit_receives(
    checked_runtime: Any,
) -> None:
    class RowCheckRecorder(RecordingModel):
        def __init__(self) -> None:
            super().__init__()
            self.row_counts: list[int] = []

        def _check_training_rows(self, train_x: Any, n_columns: int) -> Any:
            self.row_counts.append(len(train_x))
            return super()._check_training_rows(train_x, n_columns)

    rows = np.column_stack([np.linspace(-2.0, 2.0, 60), np.linspace(-1.0, 1.0, 60)])
    problem = _constrained_problem()
    model = RowCheckRecorder()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=model,
        initializer=FixedInitializer(rows),
        termination=max_fe(61),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        result = runtime.run()
        live = runtime.optimizer.strategy.surrogate_manager.surrogate
    assert result.fe > 0
    assert live.row_counts
    assert max(live.row_counts) <= 50

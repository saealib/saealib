"""Components read problem-derived values from the bound problem."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.driven_runtimes import strategy_runtime_context
from _support.narrowing import root_strategy
from _support.problems import (
    bounded_sequence_problem,
    maximised_sphere_problem,
    missing_encoder_problem,
    mixed_variable_problem,
    optional_constraint_sphere_problem,
    repeated_sphere_problem,
    weighted_permutation_problem,
)
from _support.run_copies import run_copy
from _support.runtime_control import drive_limited
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import (
    baseline_ga,
    genome_algorithm,
    individual_strategy,
    rbf_surrogate_manager,
    sequence_genome_algorithm,
)
from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA  # noqa: N811

from saealib import (
    PSO,
    DirectStrategy,
    EqualityConstraint,
    GenerationBasedStrategy,
    GradientRepair,
    IndividualBasedStrategy,
    InequalityConstraint,
    PreSelectionStrategy,
    Problem,
    max_gen,
)
from saealib.acquisition import (
    AcquisitionFunction,
    MeanPrediction,
    ProbabilityOfFeasibility,
    ProductOfFeasibility,
)
from saealib.algorithm.pymoo_algorithm import PymooAlgorithm
from saealib.component._bindings import _observe
from saealib.component.base import Component
from saealib.component.config import capture_configuration
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.diagnostics import Severity
from saealib.evaluator import SerialEvaluator
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution._optimization_parts import _optimization_parts
from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import (
    Optimizer,
    StepStatus,
)
from saealib.execution.preparation import _problem_checks, preparation_diagnostics
from saealib.initializer import GenomeInitializer
from saealib.initializer import RandomInitializer as DrivenRandom
from saealib.space import PermutationSpace
from saealib.surrogate import SklearnGPRSurrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.training_set import (
    ConstraintObjectiveSet,
    FeasibilityClassificationSet,
)


def _box_problem(dim: int, low: float, high: float, direction: float = -1.0) -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=dim,
        n_obj=1,
        direction=np.asarray([direction]),
        lb=[low] * dim,
        ub=[high] * dim,
    )


def _algorithm_for_source(kind: str, source: Problem) -> Any:
    if kind == "ga":
        return baseline_ga(source)
    if kind == "pso":
        return PSO()
    assert kind == "pymoo"
    return PymooAlgorithm(PymooGA(pop_size=4))


def _run_direct(algorithm: Any, problem: Problem) -> Any:
    strategy = DirectStrategy(4, algorithm=algorithm)
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(4, 4), termination=max_gen(2)
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=5)
    try:
        assert drive_limited(runtime)[-1] is StepStatus.FINISHED
        return runtime.optimization.observation
    finally:
        runtime.close()


def _sequence_strategy(kind: str, source: Problem) -> Any:
    algorithm = sequence_genome_algorithm(source)
    if kind == "ib":
        return IndividualBasedStrategy(
            0.4,
            algorithm=algorithm,
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=MeanPrediction(),
        )
    if kind == "ps":
        return PreSelectionStrategy(
            6,
            2,
            algorithm=algorithm,
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=MeanPrediction(),
        )
    assert kind == "gb"
    return GenerationBasedStrategy(
        1,
        algorithm=algorithm,
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )


@pytest.mark.parametrize("kind", ["ga", "pso", "pymoo"])
def test_algorithm_configuration_uses_each_bound_problems_bounds(kind: str) -> None:
    source = _box_problem(2, -5.0, 5.0)
    targets = (
        _box_problem(2, 100.0, 101.0),
        _box_problem(2, -100.0, 100.0),
        _box_problem(3, -5.0, 5.0),
    )
    for target in targets:
        algorithm = _algorithm_for_source(kind, source)
        observation = _run_direct(algorithm, target)
        for collection in (observation.archive, observation.population):
            x = np.asarray(collection.get_array("x"))
            assert x.shape[1] == target.dim
            assert np.all(x >= target.lb)
            assert np.all(x <= target.ub)


@pytest.mark.parametrize("kind", ["ib", "ps", "gb"])
def test_surrogate_strategies_use_bound_problems_default_encoder(kind: str) -> None:
    source = bounded_sequence_problem(2)
    target = bounded_sequence_problem(6)
    strategy = _sequence_strategy(kind, source)
    with strategy_runtime_context(
        target,
        strategy,
        initializer=GenomeInitializer(9, 6),
        termination=max_gen(2),
        seed=7,
    ) as runtime:
        assert drive_limited(runtime)[-1] is StepStatus.FINISHED
        archive = runtime.optimization.published.archive
        assert len(archive) > 0
        assert target.space.validate(archive.genomes).valid


def test_preparation_reports_default_encoder_of_given_problem() -> None:
    target = bounded_sequence_problem(6)
    strategy = IndividualBasedStrategy(
        0.4,
        algorithm=sequence_genome_algorithm(target),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, target)
    selected = [
        item
        for item in diagnostics
        if item.code == "feature_encoder_default_selected"
        and item.path == Position.parse("strategy")
    ]
    assert len(selected) == 1
    assert selected[0].severity is Severity.WARNING


def test_preparation_reports_missing_encoder_as_error() -> None:
    object_problem = missing_encoder_problem()
    strategy = IndividualBasedStrategy(
        0.4,
        algorithm=baseline_ga(optional_constraint_sphere_problem()),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, object_problem)
    selected = [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR and item.path == Position.parse("strategy")
    ]
    assert len(selected) == 1
    assert selected[0].code == "unresolved_service"
    assert "FeatureEncoder" in selected[0].message


class _RecordingDirection(MeanPrediction):
    accepts = ("objective", "score")
    requires_uncertainty = False

    def __init__(self) -> None:
        super().__init__()
        self.read_directions: list[np.ndarray] = []

    def score(self, prediction: Any, reference: Any = None, rng: Any = None) -> Any:
        self.read_directions.append(np.asarray(self.direction, dtype=float).copy())
        return super().score(prediction, reference, rng=rng)


def test_user_acquisition_reads_bound_problem_direction_when_unset() -> None:
    for problem in (optional_constraint_sphere_problem(), maximised_sphere_problem()):
        acquisition = _RecordingDirection()
        strategy = individual_strategy(
            problem,
            manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
            acquisition=acquisition,
        )
        with strategy_runtime_context(
            problem, strategy, termination=max_gen(1), seed=29
        ) as runtime:
            assert drive_limited(runtime)[-1] is StepStatus.FINISHED
        assert acquisition.read_directions
        for direction in acquisition.read_directions:
            np.testing.assert_array_equal(direction, problem.direction)


def test_configuration_holds_no_bounds_problem_or_direction() -> None:
    source = _box_problem(2, -5.0, 5.0)
    for algorithm in (
        baseline_ga(source),
        PSO(),
        PymooAlgorithm(PymooGA(pop_size=4)),
    ):
        parameters = dict(
            capture_configuration(build_tree(algorithm))[Position.root()].parameters
        )
        assert "bounds" not in parameters
    acquisition = MeanPrediction()
    strategy = IndividualBasedStrategy(
        0.4,
        algorithm=baseline_ga(source),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=acquisition,
    )
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    configuration = capture_configuration(build_tree(root))
    strategy_parameters = dict(configuration[Position.parse("strategy")].parameters)
    assert "problem" not in strategy_parameters
    acquisition_parameters = dict(
        configuration[Position.parse("strategy.acquisition")].parameters
    )
    assert "direction" not in acquisition_parameters
    with strategy_runtime_context(
        source, strategy, termination=max_gen(1), seed=5
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert acquisition.direction.tolist() == [-1.0]
        bound = capture_configuration(runtime.tree)
        stored = dict(bound[runtime.tree.position_of(acquisition)].parameters)
        assert "direction" not in stored


def test_each_optimization_is_checked_against_the_problem_it_solves() -> None:
    problem = optional_constraint_sphere_problem()
    outer = individual_strategy(problem)
    outer.inner = Optimizer(
        strategy=individual_strategy(problem),
        initializer=DrivenRandom(8, 5),
        termination=max_gen(2),
    )
    root = Optimizer(
        strategy=outer, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    parts = _optimization_parts(build_tree(root))
    selected = {
        str(position): [
            str(item.path)
            for item in _problem_checks(part, problem)
            if item.code == "feature_encoder_default_selected"
        ]
        for position, part in parts.items()
    }
    assert selected == {
        str(Position.root()): ["strategy"],
        "strategy.inner": ["strategy.inner.strategy"],
    }


def test_an_inner_optimization_is_not_refused_for_the_outer_problem() -> None:
    problem = repeated_sphere_problem(n_obj=2)
    outer = DirectStrategy(n_offspring=3, algorithm=baseline_ga(problem))
    outer.inner = Optimizer(
        strategy=DirectStrategy(n_offspring=3, algorithm=PSO()),
        initializer=DrivenRandom(8, 5),
        termination=max_gen(2),
    )
    root = Optimizer(
        strategy=outer, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    assert [item for item in diagnostics if item.severity is Severity.ERROR] == []
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=5)
    try:
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()


def test_strategy_without_usable_encoder_is_refused_before_initial_evaluation() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = individual_strategy(problem, feature_encoder=object())
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    evaluator = ScriptedEvaluator()
    with pytest.raises(ConfigurationError) as raised:
        _runtime_configured(root, problem, evaluator, seed=5)
    assert raised.value.code == "component_protocol_mismatch"
    assert raised.value.diagnostics[0].path == Position.parse("strategy")
    assert evaluator.submitted == []


def test_strategy_without_usable_encoder_is_refused_when_entering_running_run() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = individual_strategy(problem)
    with strategy_runtime_context(
        problem,
        strategy,
        termination=max_gen(2),
        seed=23,
        on_rejection="stop",
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        published = runtime.optimization.published
        charged = runtime.ledger.charged
        bad = individual_strategy(problem, feature_encoder=object())
        runtime.request(ReplaceComponent(runtime.tree.position_of(strategy), bad))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert [item.code for item in raised.value.diagnostics] == [
            "component_protocol_mismatch"
        ]
        assert raised.value.diagnostics[0].path == Position.parse("strategy")
        assert root_strategy(runtime, IndividualBasedStrategy) is strategy
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
        assert runtime.ledger.charged == charged


def test_default_encoder_for_permutation_warns_when_entering_running_run() -> None:
    problem = Problem(
        func=lambda g: np.asarray([float(sum(g))]),
        dim=4,
        n_obj=1,
        direction=np.asarray([-1.0]),
        space=PermutationSpace(4),
    )
    strategy = individual_strategy(problem, algorithm=genome_algorithm(problem))
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=GenomeInitializer(10, 10),
        termination=max_gen(2),
        seed=17,
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        replacement = individual_strategy(problem, algorithm=genome_algorithm(problem))
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(strategy), replacement)
        )
        with pytest.warns(RuntimeWarning, match="feature_encoder_default_selected"):
            assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement, changed=())
        assert root_strategy(runtime, IndividualBasedStrategy) is replacement
        assert runtime.configuration_version == version + 1


@pytest.mark.parametrize(
    ("constraints", "acquisition", "argument"),
    [
        (
            [InequalityConstraint(lambda x: float(x[0]), threshold=1.0)],
            ProbabilityOfFeasibility(constraint_idx=1),
            "constraint_idx",
        ),
        (
            [InequalityConstraint(lambda x: float(x[0]), threshold=1.0)],
            ProbabilityOfFeasibility(obj_idx=1),
            "constraint_idx",
        ),
        (
            [InequalityConstraint(lambda x: float(x[0]), threshold=1.0)],
            ProductOfFeasibility(constraint_indices=[1]),
            "constraint_indices",
        ),
    ],
)
def test_acquisition_constraint_selection_is_checked_at_preparation(
    constraints, acquisition, argument
) -> None:
    problem = Problem(
        lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.asarray([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=constraints,
    )
    strategy = individual_strategy(
        problem,
        manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
        acquisition=acquisition,
    )
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    found = [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR
        and item.path == Position.parse("strategy.acquisition")
    ]
    assert len(found) == 1
    assert argument in found[0].message


@pytest.mark.parametrize(
    "acquisition",
    [ProbabilityOfFeasibility(), ProductOfFeasibility()],
    ids=lambda acquisition: type(acquisition).__name__,
)
def test_acquisition_refuses_zero_equality_tolerance_at_preparation(
    acquisition: AcquisitionFunction,
) -> None:
    problem = Problem(
        lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.asarray([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[EqualityConstraint(lambda x: float(x[0]), tolerance=0.0)],
    )
    strategy = individual_strategy(
        problem,
        manager=GlobalSurrogateManager(SklearnGPRSurrogate(), ConstraintObjectiveSet()),
        acquisition=acquisition,
    )
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    found = [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR
        and item.path == Position.parse("strategy.acquisition")
    ]
    assert len(found) == 1
    assert "set a tolerance" in found[0].message


class _ReadingOtherComponent(Component):
    def __init__(self, acquisition: AcquisitionFunction) -> None:
        self.acquisition = acquisition

    @property
    def reading(self) -> Any:
        return self.acquisition.direction


def test_direction_read_while_another_component_is_observed_uses_bound_problem() -> (
    None
):
    problem = optional_constraint_sphere_problem()
    acquisition = MeanPrediction()
    strategy = individual_strategy(problem, acquisition=acquisition)
    other = _ReadingOtherComponent(acquisition)
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(1), seed=5
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        observed = _observe(other, "reading").value
        np.testing.assert_array_equal(observed, problem.direction)


def test_swarm_rejects_incompatible_bound_problem_before_initial_evaluation() -> None:
    for problem, match in (
        (repeated_sphere_problem(n_obj=2), "one objective"),
        (mixed_variable_problem(), "continuous"),
    ):
        algorithm = PSO()
        strategy = DirectStrategy(n_offspring=4, algorithm=algorithm)
        root = Optimizer(
            strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
        )
        evaluator = ScriptedEvaluator()
        with pytest.raises(ConfigurationError, match=match):
            _runtime_configured(root, problem, evaluator, seed=5)
        assert evaluator.submitted == []


def test_swarm_rejects_bound_problem_when_entering_running_run() -> None:
    problem = repeated_sphere_problem(n_obj=2)
    algorithm = baseline_ga(problem)
    strategy = DirectStrategy(n_offspring=4, algorithm=algorithm)
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(3)
    )
    runtime = _runtime_configured(
        root, problem, ScriptedEvaluator(), seed=5, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        replacement = PSO()
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(algorithm), replacement)
        )
        with pytest.raises(ReplacementRejectedError, match="one objective"):
            runtime.step()
        assert root_strategy(runtime, DirectStrategy).algorithm is algorithm
        assert runtime.configuration_version == version
    finally:
        runtime.close()


def test_genome_ga_rejects_problem_without_codec_before_initial_evaluation() -> None:
    component = genome_algorithm(weighted_permutation_problem())
    problem = weighted_permutation_problem()
    problem.space.services.register("GenomeCodec", None)
    strategy = DirectStrategy(n_offspring=3, algorithm=component)
    root = Optimizer(
        strategy=strategy, initializer=GenomeInitializer(8, 5), termination=max_gen(2)
    )
    evaluator = ScriptedEvaluator()
    with pytest.raises(ConfigurationError, match=r"encode|GenomeCodec"):
        _runtime_configured(root, problem, evaluator, seed=5)
    assert evaluator.submitted == []


def test_genome_ga_rejects_problem_without_codec_when_entering_running_run() -> None:
    problem = weighted_permutation_problem()
    algorithm = genome_algorithm(problem)
    strategy = DirectStrategy(n_offspring=3, algorithm=algorithm)
    root = Optimizer(
        strategy=strategy, initializer=GenomeInitializer(8, 5), termination=max_gen(3)
    )
    runtime = _runtime_configured(
        root, problem, ScriptedEvaluator(), seed=5, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        problem.space.services.register("GenomeCodec", None)
        version = runtime.configuration_version
        replacement = genome_algorithm(weighted_permutation_problem())
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(algorithm), replacement)
        )
        with pytest.raises(ReplacementRejectedError, match=r"encode|GenomeCodec"):
            runtime.step()
        assert root_strategy(runtime, DirectStrategy).algorithm is algorithm
        assert runtime.configuration_version == version
    finally:
        runtime.close()


def test_a_missing_service_gives_the_same_diagnostic_at_every_entry() -> None:
    message = "Required service 'GenomeCodec' is not provided by this SearchSpace"

    def described(diagnostics: Any) -> list[tuple[Any, ...]]:
        return [
            (item.code, str(item.path), item.message)
            for item in diagnostics
            if item.severity is Severity.ERROR
        ]

    def root_for(problem: Problem) -> Optimizer:
        strategy = DirectStrategy(n_offspring=3, algorithm=genome_algorithm(problem))
        return Optimizer(
            strategy=strategy,
            initializer=GenomeInitializer(8, 5),
            termination=max_gen(3),
        )

    expected = [("component_protocol_mismatch", "strategy.algorithm", message)]
    problem = weighted_permutation_problem()
    evaluator = ScriptedEvaluator()
    runtime = _runtime_configured(
        root_for(problem), problem, evaluator, seed=5, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        del problem.space.services._services["GenomeCodec"]
        assert expected[0] in described(
            preparation_diagnostics(root_for(problem), problem)[1]
        )
        unused = ScriptedEvaluator()
        with pytest.raises(ConfigurationError) as initial:
            _runtime_configured(root_for(problem), problem, unused, seed=5)
        assert described(initial.value.diagnostics) == expected
        assert unused.submitted == []

        current = root_strategy(runtime, DirectStrategy).algorithm
        runtime.request(
            ReplaceComponent(
                runtime.tree.position_of(current), genome_algorithm(problem)
            )
        )
        with pytest.raises(ReplacementRejectedError) as entering:
            runtime.step()
        assert described(entering.value.diagnostics) == expected
        assert root_strategy(runtime, DirectStrategy).algorithm is current
    finally:
        runtime.close()


class _MissingIntervals(InequalityConstraint):
    def violation_from_value(self, g: float) -> float:
        return max(0.0, self.threshold - g)


class _WrongIntervals(InequalityConstraint):
    def violation_from_value(self, g: float) -> float:
        return max(0.0, g)

    def feasible_intervals(self):
        return ((-np.inf, 1.0),)


@pytest.mark.parametrize(
    "acquisition",
    [ProbabilityOfFeasibility(), ProductOfFeasibility()],
    ids=lambda acquisition: type(acquisition).__name__,
)
@pytest.mark.parametrize(
    ("constraint", "message"),
    [(_MissingIntervals, "_MissingIntervals"), (_WrongIntervals, "0.999999")],
    ids=("missing-method", "disagreeing-intervals"),
)
def test_acquisition_refuses_unusable_constraint_intervals_at_preparation(
    acquisition: AcquisitionFunction, constraint, message
) -> None:
    problem = Problem(
        lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.asarray([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[constraint(lambda x: float(x[0]))],
    )
    strategy = individual_strategy(
        problem,
        manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
        acquisition=acquisition,
    )
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    found = [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR
        and item.path == Position.parse("strategy.acquisition")
    ]
    assert len(found) == 1
    assert message in found[0].message


def test_gradient_repair_refuses_unusable_constraint_intervals_at_preparation() -> None:
    problem = Problem(
        lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.asarray([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[_MissingIntervals(lambda x: float(x[0]))],
    )
    root = Optimizer(
        problem,
        strategy=DirectStrategy(),
        repair=GradientRepair(),
        termination=max_gen(2),
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    found = [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR and item.path == Position.parse("repair")
    ]
    assert len(found) == 1
    assert found[0].code == "invalid_constraint_intervals"
    assert "_MissingIntervals" in found[0].message
    assert "feasible_intervals" in found[0].message


@pytest.mark.parametrize(
    "acquisition",
    [ProbabilityOfFeasibility(), ProductOfFeasibility()],
    ids=lambda acquisition: type(acquisition).__name__,
)
def test_feasibility_probabilities_refuse_labels_at_preparation_with_advice(
    acquisition: AcquisitionFunction,
) -> None:
    problem = Problem(
        lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.asarray([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(x[0]), threshold=1.0)],
    )
    strategy = individual_strategy(
        problem,
        manager=GlobalSurrogateManager(
            SklearnGPRSurrogate(), FeasibilityClassificationSet()
        ),
        acquisition=acquisition,
    )
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    found = [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR
        and item.path == Position.parse("strategy.acquisition")
    ]
    assert len(found) == 1
    assert "classification model" in found[0].message
    assert "MeanPrediction" in found[0].message


@pytest.mark.parametrize(
    "acquisition",
    [ProbabilityOfFeasibility(), ProductOfFeasibility()],
    ids=lambda acquisition: type(acquisition).__name__,
)
def test_feasibility_probabilities_refuse_objective_predictions_at_preparation(
    acquisition: AcquisitionFunction,
) -> None:
    problem = Problem(
        lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.asarray([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(x[0]), threshold=1.0)],
    )
    strategy = individual_strategy(
        problem,
        manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
        acquisition=acquisition,
    )
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    found = [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR
        and item.path == Position.parse("strategy.acquisition")
    ]
    assert len(found) == 1
    assert "objective values" in found[0].message


@pytest.mark.parametrize("kind", ("objective", "constraint"))
def test_pof_requires_explicit_obj_idx_at_preparation_when_columns_are_known(
    kind: str,
) -> None:
    if kind == "objective":
        problem = Problem(
            lambda x: np.asarray(
                [float(x[0] ** 2 + x[1] ** 2), float((x[0] - 1.0) ** 2 + x[1] ** 2)]
            ),
            dim=2,
            n_obj=2,
            direction=np.asarray([-1.0, -1.0]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
            constraints=[InequalityConstraint(lambda x: float(x[0]), threshold=1.0)],
        )
        manager = rbf_surrogate_manager(SklearnGPRSurrogate())
    else:
        problem = Problem(
            lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
            dim=2,
            n_obj=1,
            direction=np.asarray([-1.0]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
            constraints=[
                InequalityConstraint(lambda x: float(x[0]), threshold=1.0),
                InequalityConstraint(lambda x: float(x[1]), threshold=1.0),
            ],
        )
        manager = GlobalSurrogateManager(
            SklearnGPRSurrogate(), ConstraintObjectiveSet()
        )
    strategy = individual_strategy(
        problem,
        manager=manager,
        acquisition=ProbabilityOfFeasibility(constraint_idx=0),
    )
    root = Optimizer(
        strategy=strategy, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    found = [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR
        and item.path == Position.parse("strategy.acquisition")
    ]
    assert len(found) == 1
    assert "obj_idx" in found[0].message

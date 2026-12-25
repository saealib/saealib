"""Published values on a driven run compared with true problem evaluations."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.strategy_nodes import ScriptedStrategy
from _support.values import (
    ValuePolicy,
    Verification,
    check_publication,
    recorded_problem,
)

from saealib import (
    GA,
    PSO,
    AsyncEvaluator,
    CrossoverBLXAlpha,
    DirectStrategy,
    EvaluateAll,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    InequalityConstraint,
    Initializer,
    LHSInitializer,
    LocalSurrogateManager,
    MeanPrediction,
    MutationUniform,
    Optimizer,
    PreSelectionStrategy,
    Problem,
    RBFSurrogate,
    RepeatedEvaluation,
    SequentialSelection,
    SerialEvaluator,
    SetParameter,
    SteadyStateStrategy,
    TrueOnlyFeedback,
    TruncationSelection,
    ViolationAggregator,
    max_gen,
    runtime_parameters,
)
from saealib.evaluators import EvaluationResult, JoblibEvaluator
from saealib.execution.driving import StepStatus
from saealib.feedback import IMPUTED, OBJECTIVE_SOURCE_CODES, SURROGATE, TRUE
from saealib.space import VectorSpace
from saealib.surrogate.rbf_kernels import GaussianKernel


def _sphere(x: Any) -> float:
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def _problem(*, direction: float = -1.0, constrained: bool = False) -> Problem:
    constraints = (
        [
            InequalityConstraint(
                lambda x: 0.5 - float(np.asarray(x, dtype=float)[0]),
                threshold=0.25,
            )
        ]
        if constrained
        else None
    )
    return Problem(
        _sphere,
        dim=2,
        n_obj=1,
        direction=np.array([direction]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=constraints,
    )


def _bimodal(x: Any) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    return np.array(
        [float(np.sum((values - 0.3) ** 2)), float(np.sum((values + 0.3) ** 2))]
    )


def _multi_problem() -> Problem:
    return Problem(
        _bimodal,
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def _ga() -> GA:
    return GA(
        CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
    )


def _manager() -> LocalSurrogateManager:
    return LocalSurrogateManager(RBFSurrogate(kernel=GaussianKernel()))


def _run(
    checked_runtime,
    problem: Problem,
    strategy: Any,
    *,
    initializer: Any = None,
    termination: Any = None,
    policy: ValuePolicy = ValuePolicy(),
    evaluator: Any = None,
    seed: int = 0,
) -> tuple[Verification, Any]:
    wrapped, recorder = recorded_problem(problem)
    optimizer = Optimizer(
        wrapped,
        strategy=strategy,
        initializer=LHSInitializer(6, 3) if initializer is None else initializer,
        termination=max_gen(1) if termination is None else termination,
    )
    verification = Verification()
    with checked_runtime(
        optimizer,
        seed=seed,
        history_channels=("summary", "front"),
        recorder=recorder,
        policy=policy,
        evaluator=evaluator,
        verification=verification,
    ) as runtime:
        runtime.run()
    return verification, runtime


def test_single_objective_serial_run_values_match_truth(checked_runtime) -> None:
    verification, runtime = _run(
        checked_runtime,
        _problem(),
        DirectStrategy(
            evaluation_planner=EvaluateAll(), feedback_builder=TrueOnlyFeedback()
        ),
    )
    assert verification.restricted == []
    assert verification.not_applicable == []
    assert len(runtime.histories) >= 1


def test_maximization_run_values_match_truth(checked_runtime) -> None:
    verification, _ = _run(checked_runtime, _problem(direction=1.0), DirectStrategy())
    assert verification.restricted == []


@pytest.mark.parametrize("threshold", (0.25, -3.0), ids=("some", "none"))
def test_constrained_run_values_match_truth(checked_runtime, threshold) -> None:
    problem = _problem(constrained=True)
    problem.constraints[0].threshold = threshold
    verification, _ = _run(checked_runtime, problem, DirectStrategy())
    assert verification.restricted == []


def test_multi_objective_front_and_pareto_archive_match_truth(checked_runtime) -> None:
    verification, _ = _run(checked_runtime, _multi_problem(), DirectStrategy())
    assert verification.restricted == []
    assert verification.not_applicable == ["history best: multiple objectives"]


def test_pso_run_values_match_truth(checked_runtime) -> None:
    verification, _ = _run(checked_runtime, _problem(), DirectStrategy(algorithm=PSO()))
    assert verification.restricted == []


def _strategy(name: str) -> Any:
    if name == "direct":
        return DirectStrategy()
    if name == "steady":
        return SteadyStateStrategy(algorithm=_ga())
    if name == "individual":
        return IndividualBasedStrategy(
            algorithm=_ga(),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
            evaluation_ratio=0.5,
        )
    if name == "pre_selection":
        return PreSelectionStrategy(
            n_candidates=10,
            n_select=3,
            algorithm=_ga(),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
        )
    if name == "generation":
        return GenerationBasedStrategy(
            2,
            algorithm=_ga(),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
        )
    raise AssertionError(name)


@pytest.mark.parametrize(
    "strategy_name",
    ["direct", "steady", "individual", "pre_selection", "generation"],
)
def test_builtin_strategy_run_values_match_truth(
    checked_runtime, strategy_name
) -> None:
    verification, _ = _run(checked_runtime, _problem(), _strategy(strategy_name))
    assert verification.restricted == []


def test_async_evaluator_run_values_match_truth(checked_runtime) -> None:
    verification, _ = _run(
        checked_runtime,
        _problem(),
        DirectStrategy(),
        evaluator=AsyncEvaluator(SerialEvaluator(), max_workers=2),
    )
    assert verification.restricted == []


class _StoredRows(Initializer):
    """Start from rows that already carry objective values."""

    def __init__(self, x: np.ndarray, f: np.ndarray | None = None) -> None:
        self.x = x
        self.f = f

    def initial_candidates(self, population, archive, *, progress, limit):
        del archive, progress, limit
        candidates = population.empty_like(capacity=len(self.x))
        candidates.extend({"x": self.x})
        if self.f is not None:
            candidates.update_array("f", self.f)
        return candidates


@pytest.mark.parametrize("generations", (0, 1))
@pytest.mark.parametrize("best", ([0.5, -0.5], [0.0, 0.0]), ids=("one", "repeated"))
def test_warm_start_with_complete_stored_rows_matches_truth(
    checked_runtime, best, generations
) -> None:
    x = np.array([[1.0, 2.0], [0.0, 0.0], best, [-1.5, 1.0]])
    f = np.array([[_sphere(row)] for row in x])
    verification, _ = _run(
        checked_runtime,
        _problem(),
        DirectStrategy(),
        initializer=_StoredRows(x, f),
        termination=max_gen(generations),
    )
    assert verification.restricted == []


def _equal_problem(n_obj: int, constrained: bool) -> Problem:
    def objective(x: Any) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        return np.asarray([float(values[0] ** 2), float(values[1] ** 2)])[:n_obj]

    return Problem(
        objective,
        dim=2,
        n_obj=n_obj,
        direction=np.full(n_obj, -1.0),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: -1.0)] if constrained else None,
    )


class _RepeatingPoint(ScriptedStrategy):
    """Propose one candidate at the given point on every step."""

    def __init__(self, point: list[float]) -> None:
        super().__init__(n=1)
        self.point = np.asarray(point, dtype=float)

    def _candidates(self, population, attempt):
        offspring = super()._candidates(population, attempt)
        offspring.update_array(
            "x", np.repeat(self.point.reshape(1, -1), len(offspring), axis=0)
        )
        return offspring


@pytest.mark.parametrize("n_obj", [1, 2])
@pytest.mark.parametrize("constrained", [False, True])
def test_different_points_with_equal_objectives_stay_in_both_archives(
    checked_runtime, n_obj, constrained
) -> None:
    problem, recorder = recorded_problem(_equal_problem(n_obj, constrained))
    points = np.array([[1.0, 0.0], [-1.0, 0.0]])
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=_StoredRows(points),
        termination=max_gen(0),
    )
    with checked_runtime(
        optimizer,
        seed=0,
        history_channels=("summary", "front"),
        recorder=recorder,
    ) as runtime:
        runtime.run()
        archive = runtime.optimizer.observation.archive
        pareto = runtime.optimizer.observation.pareto_archive
        assert np.asarray(archive.get_array("id")[: len(archive)]).tolist() == [0, 1]
        assert np.asarray(pareto.get_array("id")[: len(pareto)]).tolist() == [0, 1]
        np.testing.assert_array_equal(
            archive.get_array("f")[: len(archive)],
            pareto.get_array("f")[: len(pareto)],
        )


def test_a_repeated_evaluation_keeps_one_pareto_row_and_history_block(
    checked_runtime,
) -> None:
    problem, recorder = recorded_problem(_problem())
    point = [1.0, 0.0]
    optimizer = Optimizer(
        problem,
        strategy=_RepeatingPoint(point),
        initializer=_StoredRows(np.array([point])),
        termination=max_gen(3),
    )
    with checked_runtime(
        optimizer,
        seed=0,
        history_channels=("summary", "front"),
        recorder=recorder,
    ) as runtime:
        runtime.run()
        archive = runtime.optimizer.observation.archive
        pareto = runtime.optimizer.observation.pareto_archive
        assert np.asarray(archive.get_array("id")[: len(archive)]).tolist() == [0]
        assert np.asarray(pareto.get_array("id")[: len(pareto)]).tolist() == [0]
        history = runtime.histories[0].history
        summary = history.channel("summary")
        assert np.all(np.asarray(summary["front_size"]) == 1)
        blocks = history.blocks("front", "f")
        assert blocks
        for block in blocks:
            np.testing.assert_array_equal(block, np.asarray([[1.0]]))


def test_an_asynchronous_repeated_evaluation_keeps_one_pareto_row(
    checked_runtime,
) -> None:
    problem, recorder = recorded_problem(_problem())
    point = [1.0, 0.0]
    optimizer = Optimizer(
        problem,
        strategy=_RepeatingPoint(point),
        initializer=_StoredRows(np.array([point])),
        termination=max_gen(2),
    )
    with checked_runtime(
        optimizer,
        seed=0,
        history_channels=("summary", "front"),
        recorder=recorder,
        evaluator=AsyncEvaluator(SerialEvaluator(), max_workers=2),
    ) as runtime:
        runtime.run()
        archive = runtime.optimizer.observation.archive
        pareto = runtime.optimizer.observation.pareto_archive
        assert np.asarray(archive.get_array("id")[: len(archive)]).tolist() == [0]
        assert np.asarray(pareto.get_array("id")[: len(pareto)]).tolist() == [0]


def test_a_failed_retried_repeated_evaluation_keeps_one_pareto_row(
    checked_runtime,
) -> None:
    problem, recorder = recorded_problem(_problem())
    point = [1.0, 0.0]
    node = _RepeatingPoint(point)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    optimizer = Optimizer(
        problem,
        strategy=node,
        initializer=_StoredRows(np.array([point])),
        termination=max_gen(1),
    )
    with checked_runtime(
        optimizer,
        seed=0,
        history_channels=("summary", "front"),
        recorder=recorder,
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="the node refused"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        archive = runtime.optimizer.observation.archive
        pareto = runtime.optimizer.observation.pareto_archive
        assert np.asarray(archive.get_array("id")[: len(archive)]).tolist() == [0]
        assert np.asarray(pareto.get_array("id")[: len(pareto)]).tolist() == [0]


@runtime_parameters("weight")
class _WeightedSum(ViolationAggregator):
    def __init__(self, weight: float) -> None:
        self.weight = weight

    def aggregate(self, violations, x, g):
        return self.weight * np.sum(violations, axis=1)


def test_a_changed_aggregator_derives_every_stored_violation_again(
    checked_runtime,
) -> None:
    problem, recorder = recorded_problem(_problem(constrained=True))
    optimizer = Optimizer(
        problem,
        initializer=LHSInitializer(6, 3),
        strategy=DirectStrategy(algorithm=PSO()),
        termination=max_gen(3),
        violation_aggregator=_WeightedSum(1.0),
    )
    weight = [1.0]
    with checked_runtime(
        optimizer,
        seed=0,
        history_channels=("summary", "front"),
        recorder=recorder,
        aggregate=lambda violations, x, g: weight[0] * np.sum(violations, axis=1),
    ) as runtime:
        runtime.step()
        runtime.step()
        weight[0] = 3.0
        runtime.request(SetParameter("violation_aggregator", "weight", 3.0))
        runtime.run()
        assert np.any(runtime.optimizer.observation.archive.get_array("cv") > 0)


def test_a_problem_given_only_a_space_is_evaluated_inside_its_bounds(
    checked_runtime,
) -> None:
    problem = Problem(
        _sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=VectorSpace(2, lb=[1.0, 1.0], ub=[2.0, 2.0]),
    )
    strategy = DirectStrategy(algorithm=PSO())
    _, runtime = _run(checked_runtime, problem, strategy, termination=max_gen(5))
    x = runtime.result().ctx.archive.get_array("x")
    assert np.all((x >= 1.0) & (x <= 2.0))


class _NoiseEvaluator(SerialEvaluator):
    """Add a fixed offset to each delivered objective value."""

    def evaluate_request(self, request, problem):
        result = super().evaluate_request(request, problem)
        return EvaluationResult(
            result.f + 0.25,
            result.g,
            candidate_ids=result.candidate_ids,
            cost=result.cost,
            noise=result.noise,
            outputs=result.outputs,
        )


def test_nondeterministic_values_are_matched_without_new_calls(checked_runtime) -> None:
    calls = [0, 0]

    def counter(x: Any) -> float:
        calls[0] += 1
        return _sphere(x) + 1e-4 * calls[0]

    def constraint(x: Any) -> float:
        calls[1] += 1
        return -1e-4 * calls[1]

    problem = Problem(
        counter,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(constraint)],
    )
    verification, runtime = _run(
        checked_runtime,
        problem,
        DirectStrategy(),
        policy=ValuePolicy(nondeterministic=True),
        termination=max_gen(1),
    )
    assert verification.restricted == [
        "nondeterministic: true rows matched recorded outcomes"
    ]
    assert calls == [runtime.optimizer.observation.fe] * 2


def test_noise_restriction_is_reported(checked_runtime) -> None:
    verification, _ = _run(
        checked_runtime,
        _problem(),
        DirectStrategy(),
        policy=ValuePolicy(noise=True),
        evaluator=_NoiseEvaluator(),
        termination=max_gen(1),
    )
    assert (
        "noise: stored f and g not compared with fresh values"
        in verification.restricted
    )
    assert "noise: lost rows matched by x without stored f" in verification.restricted


def test_partial_failure_skips_failed_row_and_keeps_others(checked_runtime) -> None:
    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        if values[0] < 0.0:
            raise RuntimeError("negative first coordinate")
        return _sphere(values)

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    x = np.array(
        [[-1.0, 0.0], [1.0, 2.0], [0.5, -0.5], [1.5, 1.0], [-0.5, 1.0], [1.2, 0.2]]
    )
    with pytest.warns(RuntimeWarning, match="evaluation failed and was skipped"):
        verification, _ = _run(
            checked_runtime,
            problem,
            DirectStrategy(),
            initializer=_StoredRows(x),
            termination=max_gen(0),
            evaluator=SerialEvaluator(on_failure="skip"),
        )
    assert verification.restricted == ["failure: fe bounded below by recorded calls"]


def test_body_exception_is_not_replaced_by_value_checks(checked_runtime) -> None:
    wrapped, recorder = recorded_problem(_problem())
    optimizer = Optimizer(
        wrapped,
        strategy=DirectStrategy(),
        initializer=LHSInitializer(6, 3),
        termination=max_gen(1),
    )
    with (
        pytest.raises(RuntimeError, match="body failed"),
        checked_runtime(
            optimizer,
            seed=0,
            history_channels=("summary", "front"),
            recorder=recorder,
        ),
    ):
        raise RuntimeError("body failed")


class _VectorizedProblem(Problem):
    """Problem whose batch path evaluates all rows in one array computation."""

    def evaluate_batch(self, x: Any):
        values = np.asarray(x, dtype=float)
        f = np.sum(values**2, axis=1, keepdims=True)
        return f, np.zeros((len(values), 0), dtype=float)


def test_vectorized_batch_problem_run_values_match_truth(checked_runtime) -> None:
    problem = _VectorizedProblem(
        _sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    verification, _ = _run(checked_runtime, problem, DirectStrategy())
    assert verification.restricted == []


def test_joblib_threading_evaluator_run_values_match_truth(checked_runtime) -> None:
    verification, _ = _run(
        checked_runtime,
        _problem(),
        DirectStrategy(),
        evaluator=JoblibEvaluator(n_jobs=2, backend="threading"),
    )
    assert verification.restricted == []


def test_process_joblib_evaluator_is_refused(checked_runtime) -> None:
    with pytest.raises(TypeError, match="process-based JoblibEvaluator"):
        _run(
            checked_runtime,
            _problem(),
            DirectStrategy(),
            evaluator=JoblibEvaluator(n_jobs=2, backend="loky"),
        )


class _FakeRows:
    def __init__(self, **columns: Any) -> None:
        self._columns = {name: np.asarray(value) for name, value in columns.items()}
        self.schema = {name: None for name in self._columns}

    def __len__(self) -> int:
        return len(self._columns["id"])

    def get_array(self, name: str) -> np.ndarray:
        return self._columns[name]


def test_population_accepts_surrogate_and_imputed_but_archive_requires_true() -> None:
    wrapped, recorder = recorded_problem(_problem())
    wrapped.func(np.array([0.0, 0.0]))
    true_code = int(OBJECTIVE_SOURCE_CODES[TRUE])
    columns = {
        "x": [[0.0, 0.0]],
        "g": np.zeros((1, 0)),
        "cv": [0.0],
        "in_bounds": [True],
    }
    archive = _FakeRows(id=[1], f=[[0.0]], objective_source=[true_code], **columns)
    population = _FakeRows(
        id=[2, 3, 4],
        x=[[0.0, 0.0]] * 3,
        f=[[0.0], [99.0], [99.0]],
        g=np.zeros((3, 0)),
        cv=[0.0, 0.0, 0.0],
        objective_source=[
            true_code,
            int(OBJECTIVE_SOURCE_CODES[SURROGATE]),
            int(OBJECTIVE_SOURCE_CODES[IMPUTED]),
        ],
    )
    observation = SimpleNamespace(archive=archive, population=population, step=1)
    verification = check_publication(observation, recorder, verification=Verification())
    assert verification.restricted == []
    bad_archive = _FakeRows(
        id=[1],
        f=[[0.0]],
        objective_source=[int(OBJECTIVE_SOURCE_CODES[SURROGATE])],
        **columns,
    )
    bad = SimpleNamespace(archive=bad_archive, population=population)
    with pytest.raises(
        AssertionError,
        match="archive row id=1 column objective_source: stored 1, true 0",
    ):
        check_publication(bad, recorder)


def test_repeated_evaluation_values_match_truth(checked_runtime) -> None:
    verification, _ = _run(
        checked_runtime,
        _problem(),
        DirectStrategy(evaluation_planner=RepeatedEvaluation(2)),
        termination=max_gen(1),
    )
    assert verification.restricted == []

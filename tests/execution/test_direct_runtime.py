"""The built-in Direct strategy and the genetic algorithm on a driven run."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from test_driver import ScriptedEvaluator

from saealib import (
    GA,
    CrossoverBLXAlpha,
    CrossoverCategorical,
    CrossoverIntegerSBX,
    MutationCategorical,
    MutationIntegerUniform,
    MutationUniform,
    SequentialSelection,
    TruncationSelection,
)
from saealib._observations import IMPUTED, TRUE
from saealib.algorithms.base import ProposalRequest, _AlgorithmComponent
from saealib.algorithms.ga import _GAComponent
from saealib.callback import CallbackManager, PostAskEvent
from saealib.component.config import capture_configuration
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.core.state import PROPOSALS_CURRENT, StateStore
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.commit import SetParameter
from saealib.execution.driver import _Runtime
from saealib.execution.driving import (
    Initializer,
    Optimizer,
    Progress,
    Proposal,
    ProposalResults,
    StepStatus,
)
from saealib.execution.evaluator import SerialEvaluator
from saealib.execution.initializer import RandomInitializer
from saealib.execution.ledger import EvaluationPlan as LedgerEvaluationPlan
from saealib.execution.ledger import PlannedEvaluation
from saealib.operators._rng import _operator_rng
from saealib.operators.crossover import Crossover
from saealib.operators.dedup import DuplicateElimination
from saealib.operators.mutation import Mutation
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.policies.evaluation import (
    EvaluateAll,
    TopKEvaluation,
    _EvaluationPlannerComponent,
)
from saealib.policies.feedback import (
    OBJECTIVE_SOURCE_CODES,
    FeedbackResult,
    NoFeedback,
    TrueOnlyFeedback,
)
from saealib.problem import Problem
from saealib.problem.constraint import (
    ConstraintHandler,
    InequalityConstraint,
    sum_violation,
)
from saealib.space import PermutationSpace, ServiceRegistry, VectorSpace
from saealib.strategies.direct import (
    DirectStrategy,
    _direct_component,
    _DirectStrategyComponent,
)
from saealib.termination import max_gen
from saealib.variables import CategoricalVariable, ContinuousVariable, IntegerVariable

DIM = 2
LOWER = [-5.0, -5.0]
UPPER = [5.0, 5.0]


# ------------------------------------------------------------------ problems


def _sphere(x: Any) -> np.ndarray:
    return np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))])


def _problem() -> Problem:
    return Problem(
        func=_sphere,
        dim=DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=LOWER,
        ub=UPPER,
    )


def _mixed_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            ContinuousVariable(-2.0, 2.0),
            IntegerVariable(-3, 3),
            CategoricalVariable(["red", "green", "blue"]),
        ],
    )


def _permutation_problem() -> Problem:
    space = PermutationSpace(4)
    return Problem(
        func=lambda g: np.asarray([float(np.sum(np.asarray(g, dtype=float)))]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def _constrained_problem(handler: Any) -> Problem:
    return Problem(
        func=_sphere,
        dim=DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=LOWER,
        ub=UPPER,
        constraints=[
            InequalityConstraint(lambda x: float(np.sum(np.asarray(x, dtype=float))))
        ],
        handler=handler,
    )


# ---------------------------------------------------------------- components


def _make_ga() -> GA:
    return GA(
        crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        mutation=MutationUniform(prob_var=0.5),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _algorithm(problem: Problem) -> _GAComponent:
    return _make_ga()._for_driver()


def _strategy(problem: Problem, n_offspring: int | None = 3) -> Any:
    """Return the driven Direct strategy over this algorithm's operators."""
    return _direct_component(n_offspring=n_offspring, algorithm=_algorithm(problem))


def _assert_problem_refused(problem: Problem, exception: type, match: str) -> None:
    evaluator = ScriptedEvaluator()
    strategy = _direct_component(n_offspring=3, algorithm=_make_ga()._for_driver())
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(8, 5), termination=max_gen(2)
    )
    with pytest.raises(exception, match=match):
        _runtime_configured(root, problem, evaluator, seed=5)
    assert evaluator.submitted == []


def _recreate(component: _GAComponent, cls: type, **options: Any) -> Any:
    """Build another algorithm component of ``cls`` with the settings given."""
    return cls(
        **options,
        crossover=component.crossover,
        mutation=component.mutation,
        parent_selection=component.parent_selection,
        survivor_selection=component.survivor_selection,
        integer_crossover=component.integer_crossover,
        integer_mutation=component.integer_mutation,
        categorical_crossover=component.categorical_crossover,
        categorical_mutation=component.categorical_mutation,
        duplicate_elimination=component.duplicate_elimination,
        variation_execution=component.variation_execution,
    )


class RecordingGA(_GAComponent):
    """Count the generations this component executes and fail on request."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.calls = {"ask": 0, "tell": 0}
        self.asked: list[list[list[float]]] = []
        self.tells: list[dict[str, Any]] = []
        self.ask_failures: list[int] = []
        self.tell_failures: list[int] = []

    def ask(self, population, archive, *, n_offspring, comparator):
        self.calls["ask"] += 1
        asked = super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )
        self.asked.append(np.asarray(asked.get_array("x")).tolist())
        if self.ask_failures:
            self.ask_failures.pop()
            raise RuntimeError("the generation refused")
        return asked

    def tell(self, population, offspring, feedback, *, comparator):
        self.calls["tell"] += 1
        self.tells.append(
            {
                "ids": _ids(offspring),
                "x": np.asarray(offspring.get_array("x")).tolist(),
            }
        )
        super().tell(population, offspring, feedback, comparator=comparator)
        if self.tell_failures:
            self.tell_failures.pop()
            raise RuntimeError("the feedback was refused")


class FixedGenomesGA(_GAComponent):
    """Generate the fixed genomes a test assigns and record the tells."""

    def __init__(self, rows: list[list[float]], **options: Any) -> None:
        super().__init__(**options)
        self.rows = rows
        self.asks: list[int] = []
        self.tells: list[list[int]] = []
        self.ask_failures: list[int] = []

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        self.asks.append(1)
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": np.asarray(self.rows, dtype=float)})
        if self.ask_failures:
            self.ask_failures.pop()
            raise RuntimeError("the generation refused")
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        self.tells.append(_ids(offspring))
        super().tell(population, offspring, feedback, comparator=comparator)


class AlwaysDrawingTruncation(TruncationSelection):
    """Draw one number before truncating, so the selection consumes randomness."""

    def __init__(self) -> None:
        super().__init__()
        self.draws: list[int] = []

    def select(self, pool, n_survivors, rng=None, *, comparator):
        generator = _operator_rng(self, rng)
        generator.random()
        self.draws.append(1)
        return super().select(pool, n_survivors, rng=rng, comparator=comparator)


class TwoCandidates(_AlgorithmComponent):
    """Return two prepared candidates per generation and count the tells."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows
        self.tells = 0

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": np.asarray(self.rows, dtype=float)})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del population, offspring, feedback, comparator
        self.tells += 1


class FixedRows(Initializer):
    """Return prepared dense rows for step 0 and let the run evaluate them."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows

    def initial_candidates(self, population, archive, *, progress, limit):
        del archive, progress, limit
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": np.asarray(self.rows, dtype=float)})
        return candidates


class EvaluatedRows(Initializer):
    """Return prepared dense rows that already carry their objective value."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows

    def initial_candidates(self, population, archive, *, progress, limit):
        del archive, progress, limit
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": np.asarray(self.rows, dtype=float)})
        candidates.update_array("f", np.asarray([_sphere(row) for row in self.rows]))
        return candidates


class EmptyPlan(_EvaluationPlannerComponent):
    """Plan nothing: the proposal's new candidates stay out of the archives."""

    def plan(self, candidates, acquisition):
        del candidates, acquisition
        return LedgerEvaluationPlan()


class PerRowPlanner(_EvaluationPlannerComponent):
    """Ask for one request per candidate, whatever the trial may evaluate."""

    def plan(self, candidates, acquisition):
        del acquisition
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        return LedgerEvaluationPlan(
            requests=tuple(
                PlannedEvaluation(candidate_ids=np.asarray([value])) for value in ids
            )
        )


class ContractPlanner(_EvaluationPlannerComponent):
    """Return the plan one test hands it."""

    def __init__(self, build: Any) -> None:
        self.build = build

    def plan(self, candidates, acquisition):
        del acquisition
        return self.build(np.asarray(candidates.get_array("id"), dtype=np.int64))


class AverageCrossover(Crossover):
    """Cross each parent group into the arithmetic mean of its parents."""

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del bounds, rng
        mean = parents_batch.mean(axis=1, keepdims=True)
        return np.repeat(mean, self.n_children, axis=1)


class ShiftMutation(Mutation):
    """Shift every candidate by a fixed offset without drawing."""

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del mutate_range, rng
        return candidates_batch + 0.25


def _ids(collection: Any) -> list[int]:
    return np.asarray(collection.get_array("id")).tolist()


def _rows(collection: Any, *names: str) -> dict[str, Any]:
    return {
        name: np.asarray(collection.get_array(name)).round(12).tolist()
        for name in names
    }


# ----------------------------------------------------------- the plain run


def test_a_randominitializer_and_three_offspring_publish_two_generations() -> None:
    problem = _problem()
    root = Optimizer(
        strategy=_strategy(problem),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=17, trace=True)
    try:
        counters = []
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
            publication = runtime.optimization.observation
            counters.append(
                (
                    publication.step,
                    runtime.optimization.gen,
                    runtime.optimization.decision_count,
                    runtime.ledger.charged,
                    len(runtime.optimization.published.archive),
                )
            )
            assert len(runtime.optimization.published.population) == 5
        assert counters == [(0, 0, 0, 8, 8), (1, 1, 1, 11, 11), (2, 2, 2, 14, 14)]
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_the_algorithm_asks_once_per_generation_and_never_tells_at_step_zero() -> None:
    problem = _problem()
    root = Optimizer(
        strategy=_strategy(problem),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
    )
    runtime = _runtime_configured(
        root, problem, ScriptedEvaluator(), seed=17, trace=True
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert _role_calls(runtime, "algorithm") == []
        assert runtime.step() is StepStatus.ADVANCED
        assert _role_calls(runtime, "algorithm") == ["ask", "tell"]
        assert runtime.step() is StepStatus.ADVANCED
        assert _role_calls(runtime, "algorithm") == ["ask", "tell", "ask", "tell"]
        assert runtime.step() is StepStatus.FINISHED
        assert _role_calls(runtime, "algorithm") == ["ask", "tell", "ask", "tell"]
    finally:
        runtime.close()


def test_every_published_row_carries_its_genome_and_evaluated_value() -> None:
    problem = _problem()
    root = Optimizer(
        strategy=_strategy(problem),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=17)
    try:
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
            archive = runtime.optimization.published.archive
            ids = _ids(archive)
            assert len(set(ids)) == len(ids)
            archive_rows = {
                candidate_id: row
                for candidate_id, row in zip(
                    ids, np.asarray(archive.get_array("x")).tolist()
                )
            }
            for candidate_id, x, f in zip(
                ids,
                np.asarray(archive.get_array("x")),
                np.asarray(archive.get_array("f")),
            ):
                assert np.allclose(np.asarray(f)[0], _sphere(x)[0])
            for collection in (
                runtime.optimization.published.population,
                runtime.optimization.published.pareto_archive,
            ):
                for candidate_id, x, f in zip(
                    _ids(collection),
                    np.asarray(collection.get_array("x")).tolist(),
                    np.asarray(collection.get_array("f")),
                ):
                    assert np.array_equal(x, archive_rows[candidate_id])
                    assert np.allclose(np.asarray(f), _sphere(x))
    finally:
        runtime.close()


def test_the_population_keeps_the_best_evaluated_rows_of_each_generation() -> None:
    problem = _problem()
    root = Optimizer(
        strategy=_strategy(problem),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
    )
    runtime = _runtime_configured(root, problem, ScriptedEvaluator(), seed=17)
    try:
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
            archive = runtime.optimization.published.archive
            order = runtime.optimization.root.comparator.rank_population(archive)
            expected = [_ids(archive)[int(row)] for row in order[:5]]
            assert _ids(runtime.optimization.published.population) == expected
    finally:
        runtime.close()


# ------------------------------------------------------- offspring counts


@pytest.mark.parametrize(
    ("n_offspring", "expected"),
    [(None, 5), (1, 1), (6, 6), (3, 3)],
    ids=["population", "one", "more-than-parents", "odd"],
)
def test_the_offspring_count_defaults_to_the_population_and_takes_explicit_values(
    n_offspring: int | None, expected: int
) -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    root = Optimizer(
        strategy=_strategy(problem, n_offspring),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
    )
    runtime = _runtime_configured(root, problem, evaluator, seed=5)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted[-1].candidate_ids) == expected
        assert runtime.ledger.charged == 8 + expected
        assert len(runtime.optimization.published.archive) == 8 + expected
        assert len(runtime.optimization.published.population) == min(5, 8 + expected)
    finally:
        runtime.close()


def test_a_hard_budget_leaving_one_row_generates_one_candidate_and_stops() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    root = Optimizer(
        strategy=_strategy(problem),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
    )
    runtime = _runtime_configured(
        root, problem.derive(hard_max_fe=9), evaluator, seed=5
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted[-1].candidate_ids) == 1
        assert runtime.ledger.charged == 9
        evaluated = int(evaluator.submitted[-1].candidate_ids[0])
        assert evaluated in _ids(runtime.optimization.published.archive)
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert len(evaluator.submitted) == 2
    finally:
        runtime.close()


# ------------------------------------------------------------ empty steps


def test_initial_evaluations_that_all_fail_raise_and_leave_the_run_unpublished() -> (
    None
):
    from saealib.exceptions import EvaluationError

    problem = _problem()
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    root = Optimizer(
        strategy=_strategy(problem),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
    )
    runtime = _runtime_configured(root, problem, evaluator, seed=5, trace=True)
    try:
        with pytest.raises(EvaluationError, match="Boom"):
            runtime.step()
        assert len(runtime.optimization.published.population) == 0
        assert len(runtime.optimization.published.archive) == 0
        assert runtime.ledger.charged == 8
        assert runtime.optimization.observation.step == 0
        evaluator.default_script = [("complete", 0)]
        assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.optimization.published.population) == 5
        assert len(runtime.optimization.published.archive) == 8
        assert runtime.ledger.charged == 16
    finally:
        runtime.close()


def test_new_candidates_with_an_empty_plan_advance_the_generation_only() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    algorithm = TwoCandidates([[0.5, 0.5], [-0.5, 0.5]])
    strategy = _direct_component(
        n_offspring=None, algorithm=algorithm, evaluation_planner=EmptyPlan()
    )
    root = Optimizer(
        strategy=strategy,
        initializer=EvaluatedRows([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
    )
    runtime = _runtime_configured(root, problem, evaluator, seed=5)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.gen == 1
        assert runtime.optimization.decision_count == 0
        assert runtime.ledger.charged == 0
        assert len(evaluator.submitted) == 0
        assert len(runtime.optimization.published.archive) == 3
        assert algorithm.tells == 0
    finally:
        runtime.close()


class CountingPlanner(_EvaluationPlannerComponent):
    """Return one request for every candidate and count the calls."""

    def __init__(self) -> None:
        self.calls = 0

    def plan(self, candidates, acquisition):
        del acquisition
        self.calls += 1
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        return LedgerEvaluationPlan.of(ids)


def test_an_algorithm_that_returns_no_candidates_ends_the_step() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    planner = CountingPlanner()
    strategy = _direct_component(
        n_offspring=3, algorithm=TwoCandidates([]), evaluation_planner=planner
    )
    root = Optimizer(
        strategy=strategy,
        initializer=EvaluatedRows([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
    )
    runtime = _runtime_configured(root, problem, evaluator, seed=5)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert planner.calls == 0
        assert (runtime.optimization.gen, runtime.optimization.decision_count) == (0, 0)
        assert len(evaluator.submitted) == 0
    finally:
        runtime.close()


def test_the_driven_evaluate_all_plans_no_request_for_no_candidates() -> None:
    problem = _problem()
    runtime = _driven_runtime(problem, SerialEvaluator(), _driven_strategy(problem))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        planner = EvaluateAll()._for_driver()
        assert (
            planner.plan(
                runtime.optimization.published.population.empty_like(capacity=0), None
            ).requests
            == ()
        )
        plan = planner.plan(runtime.optimization.published.population, None)
        assert len(plan.requests) == 1
        assert plan.requests[0].candidate_ids.tolist() == _ids(
            runtime.optimization.published.population
        )
    finally:
        runtime.close()


def test_a_plan_with_an_empty_request_is_refused_before_issuing() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    strategy = _driven_strategy(
        problem,
        evaluation_planner=ContractPlanner(
            lambda ids: LedgerEvaluationPlan.of(ids[:0])
        ),
    )
    runtime = _driven_runtime(problem, evaluator, strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="empty candidate ID list"):
            runtime.step()
        assert len(evaluator.submitted) == 1
        assert runtime.ledger.charged == 8
        assert runtime.optimization.observation.step == 0
        assert runtime.optimization.decision_count == 0
        assert runtime.optimization._next_plan_key == 1
        assert not runtime.optimization._plans
    finally:
        runtime.close()


def _role_calls(runtime: _Runtime, role: str) -> list[str]:
    """Return the method names the run recorded for one role, in call order."""
    return [
        record.method for record in runtime.hooks.trace or () if record.role == role
    ]


# ------------------------------------------------- the public Direct path

FIXED = np.array(
    [
        [-4.0, -3.0],
        [-2.0, 1.0],
        [0.5, 2.5],
        [1.0, -1.0],
        [2.0, 0.0],
        [3.0, 3.0],
        [-1.0, 4.0],
        [4.0, -4.0],
    ]
)


def _fixed_samples(problem: Problem, rng: Any, count: int) -> np.ndarray:
    del problem, rng
    return FIXED[:count].copy()


class Recorder(ScriptedEvaluator):
    """Record the batch and the requests a path evaluates."""

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[list[list[float]]] = []
        self.requests: list[dict[str, Any]] = []

    def evaluate_batch(self, x, problem):
        self.batches.append(_genome_rows(x))
        return super().evaluate_batch(x, problem)

    def submit(self, request, problem):
        self.requests.append(
            {
                "id": int(request.request_id),
                "ids": np.asarray(request.candidate_ids, dtype=np.int64).tolist(),
                "x": _genome_rows(request.payload),
            }
        )
        return super().submit(request, problem)


class RecordingBuilder(TrueOnlyFeedback):
    """Record the successful rows and the parent population of each delivery."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "ids": np.asarray(evaluated_indices, dtype=np.int64).tolist(),
                "values": None
                if evaluation is None
                else np.asarray(evaluation.f).round(12).tolist(),
                "parents": np.asarray(population.get_array("x")).round(12).tolist(),
            }
        )
        return super().build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )


class CopyCrossover(Crossover):
    """Copy the first parent of each group into every child."""

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del bounds, rng
        sample = parents_batch[:, :1, :]
        return np.repeat(sample, self.n_children, axis=1)


class HalvingCrossover(Crossover):
    """Halve the first parent of each group into every child."""

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del bounds, rng
        halved = parents_batch[:, :1, :] * 0.5
        return np.repeat(halved, self.n_children, axis=1)


class NoMutation(Mutation):
    """Return the candidates unchanged."""

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del mutate_range, rng
        return candidates_batch


def _genome_rows(batch: Any) -> list[list[float]]:
    array = np.atleast_2d(np.asarray(getattr(batch, "array", batch), dtype=float))
    return array.round(12).tolist()


def _ga_for(
    *,
    crossover: Crossover | None = None,
    mutation: Mutation | None = None,
) -> GA:
    return GA(
        crossover=AverageCrossover() if crossover is None else crossover,
        mutation=ShiftMutation() if mutation is None else mutation,
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _public_optimizer(
    problem: Problem,
    evaluator: SerialEvaluator,
    builder: TrueOnlyFeedback,
    *,
    crossover: Crossover | None = None,
    mutation: Mutation | None = None,
) -> Any:
    strategy = DirectStrategy(3)
    strategy.feedback_builder = builder
    return (
        PublicOptimizer(problem)
        .set_initializer(RandomInitializer(8, 5, seed=5))
        .set_algorithm(_ga_for(crossover=crossover, mutation=mutation))
        .set_strategy(strategy)
        .set_evaluator(evaluator)
        .set_termination(max_gen(2))
    )


def _driven_strategy(
    problem: Problem,
    *,
    n_offspring: int | None = 3,
    crossover: Crossover | None = None,
    mutation: Mutation | None = None,
    algorithm: Any = None,
    **options: Any,
) -> Any:
    if algorithm is None:
        algorithm = _ga_for(crossover=crossover, mutation=mutation)._for_driver()
    return _direct_component(n_offspring=n_offspring, algorithm=algorithm, **options)


def _driven_runtime(
    problem: Problem,
    evaluator: SerialEvaluator,
    strategy: Any,
    *,
    initializer: Initializer | None = None,
    **options: Any,
) -> _Runtime:
    root = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(8, 5) if initializer is None else initializer,
        termination=max_gen(2),
    )
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(root, problem, evaluator, seed=5, **options)


def _step_record(
    step: int,
    gen: int,
    decision_count: int,
    fe: int,
    population: Any,
    archive: Any,
    pareto: Any,
    requests: list[dict[str, Any]],
    calls: list[dict[str, Any]],
) -> dict[str, Any]:
    request_ids = [
        int(value)
        for request in requests
        if request["ids"] is not None
        for value in request["ids"]
    ]
    return {
        "step": step,
        "gen": gen,
        "decision_count": decision_count,
        "fe": fe,
        "population": _rows(population, "x", "f", "g", "cv"),
        "archive": _rows(archive, "x", "f", "g", "cv"),
        "pareto": _rows(pareto, "x", "f", "g", "cv"),
        "request_x": [request["x"] for request in requests],
        "request_rows": [
            None if request["ids"] is None else len(request["ids"])
            for request in requests
        ],
        "feedback": [
            {
                "positions": [request_ids.index(int(value)) for value in call["ids"]],
                "values": call["values"],
                "parents": call["parents"],
            }
            for call in calls
        ],
    }


def test_a_fixed_input_direct_run_matches_the_public_direct_run(monkeypatch) -> None:
    monkeypatch.setattr(
        "saealib.execution.initializer._uniform_samples", _fixed_samples
    )
    problem = _problem()
    public_evaluator, public_builder = Recorder(), RecordingBuilder()
    optimizer = _public_optimizer(problem, public_evaluator, public_builder)
    iterator = optimizer.iterate()
    public: list[dict[str, Any]] = []
    proposals: list[tuple[int, int]] = []
    seen_requests = seen_calls = 0
    for _ in range(3):
        state = next(iterator)
        if state.step == 0:
            requests = [{"ids": None, "x": public_evaluator.batches[0]}]
        else:
            requests = public_evaluator.requests[seen_requests:]
            assert len(requests) == 1
            assert requests[0]["ids"] == _ids(state.offspring)
            proposals.append(
                (int(state.get_state(PROPOSALS_CURRENT)), requests[0]["id"])
            )
        seen_requests = len(public_evaluator.requests)
        calls = public_builder.calls[seen_calls:]
        seen_calls = len(public_builder.calls)
        public.append(
            _step_record(
                state.step,
                state.gen,
                state.decision_count,
                state.fe,
                state.population,
                state.archive,
                state.pareto_archive,
                requests,
                calls,
            )
        )

    driven_evaluator, driven_builder = Recorder(), RecordingBuilder()
    runtime = _driven_runtime(
        problem,
        driven_evaluator,
        _driven_strategy(problem, feedback_builder=driven_builder),
    )
    try:
        driven: list[dict[str, Any]] = []
        seen_requests = seen_calls = 0
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
            if runtime.optimization.observation.step == 0:
                requests = [{"ids": None, "x": driven_evaluator.requests[0]["x"]}]
            else:
                requests = driven_evaluator.requests[seen_requests:]
            seen_requests = len(driven_evaluator.requests)
            calls = driven_builder.calls[seen_calls:]
            seen_calls = len(driven_builder.calls)
            driven.append(
                _step_record(
                    runtime.optimization.observation.step,
                    runtime.optimization.gen,
                    runtime.optimization.decision_count,
                    runtime.ledger.charged,
                    runtime.optimization.published.population,
                    runtime.optimization.published.archive,
                    runtime.optimization.published.pareto_archive,
                    requests,
                    calls,
                )
            )
        assert public == driven
        assert [record["request_rows"] for record in driven] == [[None], [3], [3]]
        assert [request["ids"] for request in driven_evaluator.requests] == [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [8, 9, 10],
            [11, 12, 13],
        ]
        assert [proposal for proposal, _ in proposals] == sorted(
            {proposal for proposal, _ in proposals}
        )
        assert [request for _, request in proposals] == sorted(
            {request for _, request in proposals}
        )
        driven_ids = [request["id"] for request in driven_evaluator.requests]
        assert driven_ids == sorted(set(driven_ids))
    finally:
        runtime.close()


def test_each_path_keys_its_pareto_archive_as_its_own_collections_do(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "saealib.execution.initializer._uniform_samples", _fixed_samples
    )
    problem = _problem()
    optimizer = _public_optimizer(
        problem,
        Recorder(),
        RecordingBuilder(),
        crossover=CopyCrossover(),
        mutation=NoMutation(),
    )
    public = list(optimizer.iterate())[-1]
    assert public.pareto_archive.key_attr == "x"
    assert len(public.archive) == 8
    runtime = _driven_runtime(
        problem,
        Recorder(),
        _driven_strategy(problem, crossover=CopyCrossover(), mutation=NoMutation()),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.published.pareto_archive.key_attr == "id"
        archive = runtime.optimization.published.archive
        pareto = runtime.optimization.published.pareto_archive
        assert len(archive) == 8
        assert len(pareto) == 3
        offspring = [8, 9, 10]
        for candidate_id in offspring[:2]:
            assert candidate_id not in _ids(archive)
            assert candidate_id in _ids(pareto)
    finally:
        runtime.close()
    runtime = _driven_runtime(
        problem,
        Recorder(),
        _driven_strategy(problem, crossover=HalvingCrossover(), mutation=NoMutation()),
        initializer=EvaluatedRows(
            [[2.0, 0.0], [3.0, 0.0], [4.0, 0.0], [5.0, 0.0], [6.0, 0.0]]
        ),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert _ids(runtime.optimization.published.pareto_archive) == [0]
        assert runtime.step() is StepStatus.ADVANCED
        pareto = runtime.optimization.published.pareto_archive
        assert 0 not in _ids(pareto)
        assert set(_ids(pareto)) == {5, 6}
        assert set(range(5)) <= set(_ids(runtime.optimization.published.archive))
    finally:
        runtime.close()


# --------------------------------------------------------------- feedback


class TellRecorder(_GAComponent):
    """Record the rows each delivery offers to the survivor selection."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.rows: list[dict[str, Any]] = []

    def tell(self, population, offspring, feedback, *, comparator):
        self.rows.append(
            {
                "ids": _ids(offspring),
                "x": np.asarray(offspring.get_array("x")).round(12).tolist(),
                "f": np.asarray(offspring.get_array("f")).round(12).tolist(),
                "g": np.asarray(offspring.get_array("g")).round(12).tolist(),
                "cv": np.asarray(offspring.get_array("cv")).round(12).tolist(),
                "source": np.asarray(offspring.get_array("objective_source")).tolist(),
                "feedback": np.asarray(feedback.candidate_ids).tolist(),
            }
        )
        super().tell(population, offspring, feedback, comparator=comparator)


class WatchBuilder(TrueOnlyFeedback):
    """Record what one delivery gives the builder and let ``rewrite`` change it."""

    def __init__(self, rewrite: Any = None) -> None:
        super().__init__()
        self.rewrite = rewrite
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "ids": np.asarray(evaluated_indices, dtype=np.int64).tolist(),
                "evaluation": evaluation,
                "prediction": prediction,
                "comparator": comparator,
            }
        )
        result = super().build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )
        if self.rewrite is None:
            return result
        return self.rewrite(result)


class ChosenBuilder(TrueOnlyFeedback):
    """Return feedback for the candidate IDs one test names."""

    def __init__(self, choose: Any) -> None:
        super().__init__()
        self.choose = choose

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
        del candidates, prediction, evaluation, problem, population, comparator
        ids = np.asarray(self.choose(np.asarray(evaluated_indices)), dtype=np.int64)
        return FeedbackResult(
            ids,
            np.zeros((len(ids), 1), dtype=np.float64),
            None,
            None,
            np.ones(len(ids), dtype=bool),
            np.zeros(len(ids), dtype=np.uint8),
        )


def test_only_rows_of_both_delivery_masks_reach_the_builder() -> None:
    problem = _problem()
    builder = WatchBuilder()
    strategy = _direct_component(
        n_offspring=3, algorithm=_algorithm(problem), feedback_builder=builder
    )
    runtime = _driven_runtime(problem, SerialEvaluator(), strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        template = runtime.optimization.published.population
        candidates = template.empty_like(capacity=3)
        candidates.extend({"x": np.asarray([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])})
        candidates.update_array("f", np.asarray([[0.05], [0.25], [0.61]]))
        candidates.update_array("g", np.zeros((3, 0)))
        candidates.update_array("cv", np.zeros(3))
        candidates._assign_ids(np.arange(3), np.asarray([11, 12, 13]))
        results = ProposalResults(
            candidates=candidates,
            predictions=None,
            plan_state=None,
            evaluated=np.asarray([False, True, True]),
            arrived=np.asarray([False, True, False]),
            final=True,
        )
        strategy.apply_results(
            results,
            template,
            runtime.optimization.published.archive,
            progress=Progress(step=1, fe=8, decision_count=0, gen=0),
            comparator=runtime.optimization.root.comparator,
        )
        call = builder.calls[0]
        assert call["ids"] == [12]
        assert call["evaluation"].candidate_ids.tolist() == [12]
        assert np.allclose(np.asarray(call["evaluation"].f), [[0.25]])
        assert np.array_equal(call["evaluation"].g, np.zeros((1, 0)))
        assert np.array_equal(call["evaluation"].cv, np.zeros(1))
    finally:
        runtime.close()


def _initial_five() -> EvaluatedRows:
    return EvaluatedRows([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 2.0], [3.0, 0.0]])


def test_an_explicit_builder_receives_the_successful_rows_of_the_delivery() -> None:
    problem = _problem()
    builder = WatchBuilder()
    algorithm = _recreate(_algorithm(problem), TellRecorder)
    strategy = _driven_strategy(problem, algorithm=algorithm, feedback_builder=builder)
    evaluator = Recorder()
    runtime = _driven_runtime(problem, evaluator, strategy, initializer=_initial_five())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        call = builder.calls[0]
        request = evaluator.requests[-1]
        assert request["ids"] == [5, 6, 7]
        payload = np.asarray(request["x"])
        assert call["prediction"] is None
        assert call["comparator"] is runtime.optimization.root.comparator
        true_values = np.asarray([_sphere(row) for row in payload])
        assert np.allclose(call["evaluation"].f, true_values)
        assert np.array_equal(
            call["evaluation"].g, np.zeros((3, problem.n_constraints))
        )
        assert np.array_equal(call["evaluation"].cv, np.zeros(3))
        rows = algorithm.rows[0]
        assert rows["ids"] == [5, 6, 7]
        assert np.allclose(np.asarray(rows["f"]), true_values)
        assert rows["source"] == [OBJECTIVE_SOURCE_CODES[TRUE]] * 3
    finally:
        runtime.close()


def test_a_reversed_subset_changes_the_selection_but_not_the_archived_values() -> None:
    problem = _problem()

    def rewrite(result: FeedbackResult) -> FeedbackResult:
        order = np.asarray([len(result.candidate_ids) - 1, 0])
        return FeedbackResult(
            np.asarray(result.candidate_ids)[order],
            np.asarray(result.f)[order] + 100.0,
            None,
            None,
            np.asarray(result.evaluated_mask)[order],
            np.full(len(order), OBJECTIVE_SOURCE_CODES[IMPUTED], dtype=np.uint8),
        )

    builder = WatchBuilder(rewrite)
    algorithm = _recreate(_algorithm(problem), TellRecorder)
    strategy = _driven_strategy(problem, algorithm=algorithm, feedback_builder=builder)
    evaluator = Recorder()
    runtime = _driven_runtime(problem, evaluator, strategy, initializer=_initial_five())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = _ids(runtime.optimization.published.population)
        assert runtime.step() is StepStatus.ADVANCED
        rows = algorithm.rows[0]
        assert rows["feedback"] == [7, 5]
        assert rows["ids"] == [7, 5]
        request = evaluator.requests[-1]
        payload = np.asarray(request["x"])
        true_values = np.asarray([_sphere(row) for row in payload])
        positions = [request["ids"].index(value) for value in (7, 5)]
        assert np.allclose(np.asarray(rows["x"]), payload[positions])
        assert np.allclose(np.asarray(rows["f"]), true_values[positions] + 100.0)
        assert rows["source"] == [OBJECTIVE_SOURCE_CODES[IMPUTED]] * 2
        assert np.array_equal(
            np.asarray(rows["g"]), np.zeros((2, problem.n_constraints))
        )
        assert np.array_equal(np.asarray(rows["cv"]), np.zeros(2))
        assert _ids(runtime.optimization.published.population) == before
        archive = runtime.optimization.published.archive
        for candidate_id in (5, 6, 7):
            row = _ids(archive).index(candidate_id)
            true = _sphere(np.asarray(archive.get_array("x"))[row])[0]
            assert np.asarray(archive.get_array("f"))[row, 0] == pytest.approx(
                true, rel=1e-12
            )
        pareto = runtime.optimization.published.pareto_archive
        assert _ids(pareto)
        for row in range(len(pareto)):
            true = _sphere(np.asarray(pareto.get_array("x"))[row])[0]
            assert np.asarray(pareto.get_array("f"))[row, 0] == pytest.approx(
                true, rel=1e-12
            )
    finally:
        runtime.close()


def test_a_worsened_child_leaves_the_parents_while_both_archives_keep_it() -> None:
    problem = _problem()

    def rewrite(result: FeedbackResult) -> FeedbackResult:
        return FeedbackResult(
            np.asarray(result.candidate_ids),
            np.asarray(result.f) + 100.0,
            None,
            None,
            np.asarray(result.evaluated_mask),
            np.asarray(result.source),
        )

    algorithm = _recreate(_algorithm(problem), FixedGenomesGA, rows=[[0.5, 0.0]])
    builder = WatchBuilder(rewrite)
    strategy = _direct_component(
        n_offspring=1, algorithm=algorithm, feedback_builder=builder
    )
    evaluator = Recorder()
    runtime = _driven_runtime(
        problem,
        evaluator,
        strategy,
        initializer=EvaluatedRows(
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0], [5.0, 0.0]]
        ),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        parents = _ids(runtime.optimization.published.population)
        assert _ids(runtime.optimization.published.pareto_archive) == [0]
        assert runtime.step() is StepStatus.ADVANCED
        request = evaluator.requests[-1]
        assert request["x"] == [[0.5, 0.0]]
        child = request["ids"][0]
        assert child == 5
        assert builder.calls[0]["ids"] == [5]
        assert np.allclose(np.asarray(builder.calls[0]["evaluation"].f), [[0.25]])
        assert _ids(runtime.optimization.published.population) == parents
        assert algorithm.tells == [[5]]
        for collection in (
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            row = _ids(collection).index(child)
            assert np.allclose(np.asarray(collection.get_array("x"))[row], [[0.5, 0.0]])
            assert np.asarray(collection.get_array("f"))[row, 0] == pytest.approx(
                0.25, rel=1e-12
            )
        assert _ids(runtime.optimization.published.pareto_archive) == [5]
    finally:
        runtime.close()


def test_missing_constraint_channels_keep_the_delivered_values() -> None:
    problem = _constrained_problem(ClampHandler())

    def rewrite(result: FeedbackResult) -> FeedbackResult:
        return FeedbackResult(
            np.asarray(result.candidate_ids),
            np.asarray(result.f) + 50.0,
            None,
            None,
            np.asarray(result.evaluated_mask),
            np.asarray(result.source),
        )

    algorithm = _recreate(_algorithm(problem), TellRecorder)
    strategy = _driven_strategy(
        problem, algorithm=algorithm, feedback_builder=WatchBuilder(rewrite)
    )
    runtime = _driven_runtime(problem, SerialEvaluator(), strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        rows = algorithm.rows[0]
        assert len(rows["ids"]) == 3
        for x, g, cv in zip(rows["x"], rows["g"], rows["cv"]):
            true_g = float(np.sum(np.asarray(x)))
            assert np.allclose(g, [true_g])
            assert cv == pytest.approx(max(true_g, 0.0))
        assert np.any(np.asarray(rows["cv"]) > 0)
    finally:
        runtime.close()


def test_a_builder_can_change_the_selection_constraints_while_archives_keep_true() -> (
    None
):
    problem = _constrained_problem(ClampHandler())

    def rewrite(result: FeedbackResult) -> FeedbackResult:
        return FeedbackResult(
            np.asarray(result.candidate_ids),
            np.asarray(result.f) + 100.0,
            np.asarray(result.g) + 10.0,
            np.asarray(result.cv) + 1.0,
            np.asarray(result.evaluated_mask),
            np.asarray(result.source),
        )

    algorithm = _recreate(_algorithm(problem), TellRecorder)
    evaluator = Recorder()
    strategy = _driven_strategy(
        problem, algorithm=algorithm, feedback_builder=WatchBuilder(rewrite)
    )
    runtime = _driven_runtime(problem, evaluator, strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        rows = algorithm.rows[0]
        request = evaluator.requests[-1]
        payload = np.asarray(request["x"])
        true_g = np.asarray([np.sum(row) for row in payload])
        true_cv = np.maximum(true_g, 0.0)
        assert len(rows["ids"]) == 3
        assert np.allclose(np.asarray(rows["g"])[:, 0], true_g + 10.0)
        assert np.allclose(np.asarray(rows["cv"]), true_cv + 1.0)
        archive = runtime.optimization.published.archive
        for row in range(len(archive)):
            stored = np.asarray(archive.get_array("x"))[row]
            assert np.allclose(
                np.asarray(archive.get_array("g"))[row, 0], np.sum(stored)
            )
            assert np.asarray(archive.get_array("cv"))[row] == pytest.approx(
                max(float(np.sum(stored)), 0.0)
            )
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "choose",
    [
        lambda ids: [int(ids[0]), 7],
        lambda ids: [int(ids[0]), 999],
    ],
    ids=["known-but-unevaluated", "outside-the-candidates"],
)
def test_a_feedback_id_the_delivery_did_not_evaluate_is_refused(choose) -> None:
    problem = _problem()
    algorithm = _recreate(_algorithm(problem), TellRecorder)
    strategy = _driven_strategy(
        problem,
        algorithm=algorithm,
        evaluation_planner=ContractPlanner(
            lambda ids: LedgerEvaluationPlan.of(ids[:2])
        ),
        feedback_builder=ChosenBuilder(choose),
    )
    runtime = _driven_runtime(
        problem, SerialEvaluator(), strategy, initializer=_initial_five()
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError):
            runtime.step()
        assert algorithm.rows == []
        assert runtime.optimization.observation.step == 0
        assert runtime.optimization.decision_count == 0
        assert _ids(runtime.optimization.published.population) == [0, 1, 2, 3, 4]
    finally:
        runtime.close()


# ------------------------------------------------- the Direct plan contract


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
                requests=(PlannedEvaluation(candidate_ids=ids[:1]),),
                completion_rule="fidelity_promotion",
            ),
            "next_fidelity",
        ),
    ],
    ids=["unknown-rule", "two-requests", "replicated-promotion", "missing-next"],
)
def test_a_plan_the_direct_step_cannot_finish_is_refused_before_issuing(
    build, message: str
) -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    strategy = _driven_strategy(problem, evaluation_planner=ContractPlanner(build))
    runtime = _driven_runtime(problem, evaluator, strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match=message):
            runtime.step()
        assert len(evaluator.submitted) == 1
        assert runtime.ledger.charged == 8
        assert runtime.optimization.observation.step == 0
        assert runtime.optimization._next_plan_key == 1
    finally:
        runtime.close()


def test_a_plan_over_the_remaining_limit_is_refused_before_issuing() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    strategy = _driven_strategy(
        problem,
        algorithm=TwoCandidates([[0.5, 0.5], [-0.5, 0.5]]),
        evaluation_planner=PerRowPlanner(),
    )
    runtime = _driven_runtime(problem, evaluator, strategy, hard_max_fe=9)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="evaluates 2 rows"):
            runtime.step()
        assert len(evaluator.submitted) == 1
        assert runtime.ledger.charged == 8
        assert runtime.optimization.observation.step == 0
        assert runtime.optimization.decision_count == 0
        assert runtime.optimization._next_plan_key == 1
    finally:
        runtime.close()


# ---------------------------------------------------------------- assembly


def test_an_explicit_planner_sits_at_its_position_and_defaults_are_fresh() -> None:
    problem = _problem()
    planner = EmptyPlan()
    first = _driven_strategy(problem, evaluation_planner=planner)
    second = _driven_strategy(problem)
    assert first.evaluation_planner is planner
    assert type(first.feedback_builder) is TrueOnlyFeedback
    assert first.feedback_builder is not second.feedback_builder
    assert second.evaluation_planner is not first.evaluation_planner


def test_an_explicit_builder_keeps_its_identity() -> None:
    problem = _problem()
    builder = TrueOnlyFeedback()
    first = _driven_strategy(problem, feedback_builder=builder)
    second = _driven_strategy(problem)
    assert first.feedback_builder is builder
    assert isinstance(first.evaluation_planner, _EvaluationPlannerComponent)
    assert first.evaluation_planner is not second.evaluation_planner


@pytest.mark.parametrize("planner", [EvaluateAll(), TopKEvaluation(2)])
def test_a_planner_of_the_public_api_is_refused_at_assembly(planner: Any) -> None:
    with pytest.raises(ConfigurationError, match="does not carry that role"):
        _direct_component(
            n_offspring=3,
            algorithm=_algorithm(_problem()),
            evaluation_planner=planner,
        )


def test_a_missing_algorithm_is_refused_at_assembly() -> None:
    with pytest.raises(ConfigurationError, match="does not carry that role"):
        _direct_component(n_offspring=3, algorithm=None)


def test_a_space_without_the_services_the_algorithm_needs_is_refused() -> None:
    _assert_problem_refused(_permutation_problem(), ConfigurationError, "BoundsService")


def _space_with(bounds: Any, dense: Any = None) -> VectorSpace:
    """Return a two-variable space that offers the services given."""
    space = VectorSpace(dim=2, lb=LOWER, ub=UPPER)
    offered = ServiceRegistry()
    offered.register("BoundsService", bounds)
    if dense is not None:
        offered.register("DenseNumericView", dense)
    space._services = offered
    return space


class ShortBounds:
    """Report one lower and one upper bound for fewer variables."""

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(1), np.ones(1)


def test_bounds_without_a_dense_view_are_refused_before_initial_evaluation() -> None:
    space = VectorSpace(dim=2, lb=LOWER, ub=UPPER)
    problem = Problem(
        func=_sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=_space_with(space.services.get("BoundsService")),
    )
    _assert_problem_refused(problem, ConfigurationError, "DenseNumericView")


def test_a_dense_view_without_the_view_method_is_refused() -> None:
    space = VectorSpace(dim=2, lb=LOWER, ub=UPPER)
    problem = Problem(
        func=_sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=_space_with(space.services.get("BoundsService"), object()),
    )
    _assert_problem_refused(problem, ConfigurationError, "get_view")


def test_bounds_of_another_width_are_refused_before_initial_evaluation() -> None:
    space = VectorSpace(dim=2, lb=LOWER, ub=UPPER)
    problem = Problem(
        func=_sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=_space_with(ShortBounds(), space.services.get("DenseNumericView")),
    )
    _assert_problem_refused(problem, ConfigurationError, "one lower bound")


def test_one_operator_instance_cannot_take_two_positions_of_the_component() -> None:
    problem = _problem()
    crossover = CrossoverBLXAlpha(prob=1.0, alpha=0.4)
    ga = GA(
        crossover=crossover,
        mutation=MutationUniform(prob_var=0.5),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
        integer_crossover=crossover,
    )
    strategy = _direct_component(n_offspring=3, algorithm=ga._for_driver())
    with pytest.raises(ConfigurationError) as refused:
        _runtime_configured(
            Optimizer(strategy=strategy, initializer=RandomInitializer(8, 5)),
            problem,
            SerialEvaluator(),
        )
    assert refused.value.code == "duplicate_component_placement"


def test_a_prepared_root_does_not_export_a_configuration_spec() -> None:
    problem = _problem()
    runtime = _driven_runtime(problem, SerialEvaluator(), _driven_strategy(problem))
    try:
        with pytest.raises(
            ValidationError, match=r"no argument refers to \(comparator"
        ):
            capture_configuration(build_tree(runtime.optimization.root)).to_spec()
    finally:
        runtime.close()


# ------------------------------------------------------- waiting and retries


def _settle(runtime: _Runtime) -> StepStatus:
    for _ in range(20):
        status = runtime.step()
        if status is not StepStatus.WAITING:
            return status
    raise AssertionError("the trial stayed open")


class HoldAfterPartial(ScriptedEvaluator):
    """Deliver one partial update of a request and hold the rest."""

    def __init__(self) -> None:
        super().__init__()
        self.hold = False
        self.held: set[int] = set()
        self.released: set[int] = set()
        self.partial: set[int] = set()

    def submit(self, request, problem):
        handle = super().submit(request, problem)
        if self.hold:
            request_id = int(request.request_id)
            self.held.add(request_id)
            self.script[request_id] = [("partial", 1), ("complete", 0)]
        return handle

    def collect(self, handle, *, wait=True):
        request_id = int(handle.backend_token[0].request_id)
        if request_id in self.held and request_id not in self.released:
            if request_id in self.partial:
                return []
            updates = super().collect(handle, wait=wait)
            if updates:
                self.partial.add(request_id)
            return updates
        return super().collect(handle, wait=wait)


class ReversedDelivery(ScriptedEvaluator):
    """Hold the first request of a plan and deliver its partner first."""

    def __init__(self) -> None:
        super().__init__()
        self.reverse = False
        self.held: int | None = None
        self.delivered: list[int] = []

    def collect(self, handle, *, wait=True):
        request, _problem = handle.backend_token
        request_id = int(request.request_id)
        if self.reverse and self.held is None:
            self.held = request_id
            return []
        updates = super().collect(handle, wait=wait)
        if updates:
            self.delivered.append(request_id)
        return updates


class ScriptedByOrder(ScriptedEvaluator):
    """Give each submitted request the script a test assigns by issue order."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[list[tuple[str, int]]] = []

    def submit(self, request, problem):
        handle = super().submit(request, problem)
        if self.scripts:
            self.script[int(request.request_id)] = self.scripts.pop(0)
        return handle


class SplitPlanner(_EvaluationPlannerComponent):
    """Ask for the candidates in two requests."""

    def plan(self, candidates, acquisition):
        del acquisition
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        split = (len(ids) + 1) // 2
        return LedgerEvaluationPlan(
            requests=(
                PlannedEvaluation(candidate_ids=ids[:split]),
                PlannedEvaluation(candidate_ids=ids[split:]),
            )
        )


class RecordingDirect(_DirectStrategyComponent):
    """Record the budget each trial borrows."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.limits: list[tuple[int, int | None]] = []

    def propose(
        self, population, archive, *, progress, limit, comparator=None
    ) -> Proposal:
        self.limits.append((progress.step, limit))
        return super().propose(
            population,
            archive,
            progress=progress,
            limit=limit,
            comparator=comparator,
        )


def test_a_partial_delivery_waits_and_feeds_back_at_the_completion() -> None:
    problem = _problem()
    evaluator = HoldAfterPartial()
    algorithm = _recreate(_algorithm(problem), TellRecorder)
    builder = WatchBuilder()
    strategy = _driven_strategy(problem, algorithm=algorithm, feedback_builder=builder)
    runtime = _driven_runtime(problem, evaluator, strategy, trace=True)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        parents = _rows(runtime.optimization.published.population, "id", "x")
        evaluator.hold = True
        assert runtime.step() is StepStatus.WAITING
        assert _role_calls(runtime, "feedback") == []
        assert algorithm.rows == []
        assert runtime.optimization.observation.step == 0
        assert _rows(runtime.optimization.published.population, "id", "x") == parents
        assert len(evaluator.submitted) == 2
        evaluator.released.add(int(evaluator.submitted[-1].request_id))
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.observation.step == 1
        assert _role_calls(runtime, "feedback") == ["build"]
        assert len(algorithm.rows) == 1
        assert builder.calls[0]["ids"] == [8, 9, 10]
        assert algorithm.rows[0]["feedback"] == builder.calls[0]["ids"]
        assert len(evaluator.submitted) == 2
    finally:
        runtime.close()


def test_a_split_plan_delivered_in_reverse_order_feeds_back_every_row() -> None:
    problem = _problem()
    evaluator = ReversedDelivery()
    algorithm = _recreate(_algorithm(problem), TellRecorder)
    strategy = _driven_strategy(
        problem, algorithm=algorithm, evaluation_planner=SplitPlanner()
    )
    runtime = _driven_runtime(problem, evaluator, strategy, max_pending=2, trace=True)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.reverse = True
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.observation.step == 1
        assert not runtime.optimization.refill
        assert _role_calls(runtime, "algorithm") == ["ask", "tell"]
        submitted = [
            (int(request.request_id), request.candidate_ids.tolist())
            for request in evaluator.submitted
        ]
        assert submitted == [
            (1, [0, 1, 2, 3]),
            (2, [4, 5, 6, 7]),
            (3, [8, 9]),
            (4, [10]),
        ]
        assert evaluator.delivered == [1, 2, 4, 3]
        assert len(algorithm.rows) == 1
        assert algorithm.rows[0]["ids"] == [8, 9, 10]
        assert runtime.ledger.charged == 11
    finally:
        runtime.close()


def test_a_completed_request_feeds_back_while_its_partner_fails() -> None:
    problem = _problem()
    evaluator = ScriptedByOrder()
    algorithm = _recreate(_algorithm(problem), TellRecorder)
    strategy = _driven_strategy(
        problem, algorithm=algorithm, evaluation_planner=SplitPlanner()
    )
    runtime = _driven_runtime(problem, evaluator, strategy, on_failure="skip")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.scripts = [[("complete", 0)], [("fail", 0)]]
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.observation.step == 1
        assert len(algorithm.rows) == 1
        assert algorithm.rows[0]["ids"] == [8, 9]
        assert algorithm.rows[0]["feedback"] == [8, 9]
        assert len(runtime.optimization.published.archive) == 10
        assert 10 not in _ids(runtime.optimization.published.archive)
        assert runtime.ledger.charged == 11
    finally:
        runtime.close()


def test_a_failed_plan_without_completed_rows_skips_the_selection() -> None:
    problem = _problem()
    evaluator = ScriptedByOrder()
    algorithm = _recreate(_algorithm(problem), TellRecorder)
    builder = WatchBuilder()
    strategy = _driven_strategy(
        problem,
        algorithm=algorithm,
        evaluation_planner=SplitPlanner(),
        feedback_builder=builder,
    )
    runtime = _driven_runtime(problem, evaluator, strategy, on_failure="skip")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        parents = _rows(runtime.optimization.published.population, "id", "x")
        evaluator.scripts = [[("fail", 0)], [("fail", 0)]]
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.observation.step == 1
        assert algorithm.rows == []
        assert builder.calls[0]["ids"] == []
        assert builder.calls[0]["evaluation"] is None
        assert _rows(runtime.optimization.published.population, "id", "x") == parents
        assert len(runtime.optimization.published.archive) == 8
    finally:
        runtime.close()


def test_an_explicit_empty_feedback_leaves_the_population_and_skips_selection() -> None:
    problem = _problem()
    algorithm = _recreate(_algorithm(problem), RecordingGA)
    strategy = _driven_strategy(
        problem, algorithm=algorithm, feedback_builder=NoFeedback()
    )
    runtime = _driven_runtime(problem, ScriptedEvaluator(), strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        parents = _rows(runtime.optimization.published.population, "id", "x", "f")
        assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.calls["tell"] == 0
        assert (
            _rows(runtime.optimization.published.population, "id", "x", "f") == parents
        )
        assert len(runtime.optimization.published.archive) == 11
    finally:
        runtime.close()


def _published(collection: Any) -> dict[str, Any]:
    """Return the ids, genomes and objectives of one published collection."""
    return _rows(collection, "id", "x", "f")


def test_an_ask_failure_rolls_back_and_the_retry_matches_an_unfailed_run() -> None:
    problem = _problem()
    failing_evaluator, plain_evaluator = ScriptedEvaluator(), ScriptedEvaluator()
    failing = _recreate(_algorithm(problem), RecordingGA)
    plain = _algorithm(problem)
    failing_runtime = _driven_runtime(
        problem, failing_evaluator, _driven_strategy(problem, algorithm=failing)
    )
    plain_runtime = _driven_runtime(
        problem, plain_evaluator, _driven_strategy(problem, algorithm=plain)
    )
    try:
        assert failing_runtime.step() is StepStatus.ADVANCED
        assert plain_runtime.step() is StepStatus.ADVANCED
        parents = _published(failing_runtime.optimization.published.population)
        archive = _published(failing_runtime.optimization.published.archive)
        pareto = _published(failing_runtime.optimization.published.pareto_archive)
        counters = (
            failing_runtime.optimization.observation.step,
            failing_runtime.optimization.gen,
            failing_runtime.optimization.decision_count,
            failing_runtime.ledger.charged,
        )
        failing.ask_failures.append(1)
        with pytest.raises(RuntimeError):
            failing_runtime.step()
        assert _published(failing_runtime.optimization.published.population) == parents
        assert _published(failing_runtime.optimization.published.archive) == archive
        assert (
            _published(failing_runtime.optimization.published.pareto_archive) == pareto
        )
        assert (
            failing_runtime.optimization.observation.step,
            failing_runtime.optimization.gen,
            failing_runtime.optimization.decision_count,
            failing_runtime.ledger.charged,
        ) == counters
        assert failing.calls["ask"] == 1
        assert failing_runtime.step() is StepStatus.ADVANCED
        assert plain_runtime.step() is StepStatus.ADVANCED
        for name in ("population", "archive", "pareto_archive"):
            assert _published(
                getattr(failing_runtime.optimization.published, name)
            ) == _published(getattr(plain_runtime.optimization.published, name))
        assert (
            failing_runtime.optimization.observation.step,
            failing_runtime.optimization.gen,
            failing_runtime.optimization.decision_count,
            failing_runtime.ledger.charged,
        ) == (
            plain_runtime.optimization.observation.step,
            plain_runtime.optimization.gen,
            plain_runtime.optimization.decision_count,
            plain_runtime.ledger.charged,
        )
        assert _published(failing_runtime.optimization.published.population) != parents
    finally:
        failing_runtime.close()
        plain_runtime.close()


def _drawing_component(problem: Problem) -> _GAComponent:
    """Return a GA component whose survivor selection always draws a number."""
    return GA(
        crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        mutation=MutationUniform(prob_var=0.5),
        parent_selection=SequentialSelection(),
        survivor_selection=AlwaysDrawingTruncation(),
    )._for_driver()


def test_a_tell_failure_retries_the_same_plan_with_one_billing() -> None:
    problem = _problem()
    evaluator, plain_evaluator = ScriptedEvaluator(), ScriptedEvaluator()
    algorithm = _recreate(_drawing_component(problem), RecordingGA)
    plain = _recreate(_drawing_component(problem), RecordingGA)
    strategy = RecordingDirect(
        n_offspring=1,
        algorithm=algorithm,
        evaluation_planner=EvaluateAll()._for_driver(),
        feedback_builder=TrueOnlyFeedback(),
    )
    runtime = _driven_runtime(problem, evaluator, strategy, hard_max_fe=9)
    plain_runtime = _driven_runtime(
        problem,
        plain_evaluator,
        _driven_strategy(problem, n_offspring=1, algorithm=plain),
    )
    adopted: list[list[int]] = []
    issue = runtime.ledger.issue

    def record_issue(plan, candidates, **options):
        records = options.get("adopt")
        if records is not None and not isinstance(records, (list, tuple)):
            records = [records]
        if records:
            adopted.append([int(record.request_id) for record in records])
        return issue(plan, candidates, **options)

    runtime.ledger.issue = record_issue
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert plain_runtime.step() is StepStatus.ADVANCED
        parents = _published(runtime.optimization.published.population)
        archive = _published(runtime.optimization.published.archive)
        pareto = _published(runtime.optimization.published.pareto_archive)
        counters = (
            runtime.optimization.observation.step,
            runtime.optimization.gen,
            runtime.optimization.decision_count,
        )
        algorithm.tell_failures.append(1)
        with pytest.raises(RuntimeError):
            runtime.step()
        assert algorithm.calls["tell"] == 1
        assert len(algorithm.survivor_selection.draws) == 1
        assert _published(runtime.optimization.published.population) == parents
        assert _published(runtime.optimization.published.archive) == archive
        assert _published(runtime.optimization.published.pareto_archive) == pareto
        assert (
            runtime.optimization.observation.step,
            runtime.optimization.gen,
            runtime.optimization.decision_count,
        ) == counters
        assert runtime.ledger.charged == 9
        first_id = int(evaluator.submitted[-1].request_id)
        assert len(evaluator.submitted[-1].candidate_ids) == 1
        assert adopted == []
        assert runtime.step() is StepStatus.ADVANCED
        assert plain_runtime.step() is StepStatus.ADVANCED
        assert adopted == [[first_id]]
        assert strategy.limits == [(1, 1), (1, 1)]
        assert len(evaluator.submitted) == 2
        for name in ("population", "archive", "pareto_archive"):
            assert _published(
                getattr(runtime.optimization.published, name)
            ) == _published(getattr(plain_runtime.optimization.published, name))
        assert (
            runtime.optimization.observation.step,
            runtime.optimization.gen,
            runtime.optimization.decision_count,
            runtime.ledger.charged,
        ) == (
            plain_runtime.optimization.observation.step,
            plain_runtime.optimization.gen,
            plain_runtime.optimization.decision_count,
            plain_runtime.ledger.charged,
        )
        assert algorithm.asked[-1] == plain.asked[-1]
        assert algorithm.tells[-1] == plain.tells[-1]
        position = Position.parse("strategy.algorithm.survivor_selection")
        assert (
            runtime.streams.stream(position).bit_generator.state
            == plain_runtime.streams.stream(position).bit_generator.state
        )
        assert len(algorithm.survivor_selection.draws) == 2
        assert len(plain.survivor_selection.draws) == 1
    finally:
        runtime.close()
        plain_runtime.close()


def test_a_parameter_change_requested_while_waiting_lands_after_the_open_plan() -> None:
    problem = _problem()
    crossover = AverageCrossover()
    evaluator = HoldAfterPartial()
    strategy = _driven_strategy(problem, crossover=crossover, mutation=NoMutation())
    runtime = _driven_runtime(problem, evaluator, strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.hold = True
        assert runtime.step() is StepStatus.WAITING
        assert crossover.prob == 1.0
        runtime.request(
            SetParameter(Position.parse("strategy.algorithm.crossover"), "prob", 0.0)
        )
        evaluator.released.add(int(evaluator.submitted[-1].request_id))
        assert runtime.step() is StepStatus.ADVANCED
        assert crossover.prob == 1.0
        parents = np.asarray(runtime.optimization.published.population.get_array("x"))
        evaluator.hold = False
        assert runtime.step() is StepStatus.ADVANCED
        assert crossover.prob == 0.0
        assert np.allclose(
            np.asarray(_genome_rows(evaluator.submitted[-1].payload)), parents[:3]
        )
    finally:
        runtime.close()


def test_a_structural_change_while_waiting_lands_after_the_open_plan() -> None:
    problem = _problem()
    evaluator = HoldAfterPartial()
    first = _recreate(
        _algorithm(problem),
        FixedGenomesGA,
        rows=[[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]],
    )
    second = _recreate(
        _algorithm(problem),
        FixedGenomesGA,
        rows=[[-1.0, -1.0], [-1.5, -1.5], [-2.0, -2.0]],
    )
    strategy = _driven_strategy(problem, algorithm=first)
    runtime = _driven_runtime(problem, evaluator, strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        evaluator.hold = True
        assert runtime.step() is StepStatus.WAITING
        strategy.pending.algorithm = second
        evaluator.released.add(int(evaluator.submitted[-1].request_id))
        assert runtime.step() is StepStatus.ADVANCED
        assert first.tells == [[8, 9, 10]]
        assert second.tells == []
        assert runtime.configuration_version == version
        evaluator.hold = False
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.configuration_version > version
        assert (len(first.asks), len(second.asks)) == (1, 1)
        assert second.tells == [[11, 12, 13]]
        assert _genome_rows(evaluator.submitted[-1].payload) == second.rows
    finally:
        runtime.close()


def test_a_structural_change_after_a_failed_trial_lands_after_the_retry() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    first = _recreate(
        _algorithm(problem), FixedGenomesGA, rows=[[0.25, 0.25], [0.5, 0.5]]
    )
    second = _recreate(
        _algorithm(problem), FixedGenomesGA, rows=[[-1.0, -1.0], [-1.5, -1.5]]
    )
    strategy = _driven_strategy(problem, algorithm=first)
    runtime = _driven_runtime(problem, evaluator, strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        first.ask_failures.append(1)
        with pytest.raises(RuntimeError):
            runtime.step()
        strategy.pending.algorithm = second
        assert runtime.step() is StepStatus.ADVANCED
        assert first.tells == [[8, 9]]
        assert second.tells == []
        assert runtime.configuration_version == version
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.configuration_version > version
        assert (len(first.asks), len(second.asks)) == (2, 1)
        assert second.tells == [[10, 11]]
        assert evaluator.submitted[-1].candidate_ids.tolist() == [10, 11]
    finally:
        runtime.close()


# ---------------------------------------------------------- random streams


@pytest.mark.parametrize("stage", ["crossover", "mutation"])
@pytest.mark.parametrize("mode", ["values", "exception"])
def test_a_sequential_hook_replacing_the_same_operator_reaches_the_rest(
    stage: str, mode: str
) -> None:
    calls: list[str] = []
    asks: list[list[float]] = []

    def replacement(values, parents_or_bounds, rng, ctx):
        del parents_or_bounds, ctx
        calls.append("replacement")
        if mode == "exception":
            raise ValueError("replacement post hook was called")
        return np.full_like(values, 1.0) + 0.01 * rng.random()

    def replace(values, parents_or_bounds, rng, ctx):
        del parents_or_bounds, rng, ctx
        calls.append("initial")
        if stage == "crossover":
            ga.crossover = CrossoverBLXAlpha(prob=0.0, alpha=0.4).with_post(replacement)
        else:
            ga.mutation = MutationUniform(prob=0.0).with_post(replacement)
        return np.full_like(values, -2.0)

    crossover = CrossoverBLXAlpha(prob=0.0, alpha=0.4)
    mutation = MutationUniform(prob=0.0)
    if stage == "crossover":
        crossover = crossover.with_post(replace)
    else:
        mutation = mutation.with_post(replace)
    ga = GA(
        crossover=crossover,
        mutation=mutation,
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
        variation_execution="sequential",
    )
    problem = _problem()
    optimizer = (
        PublicOptimizer(problem, seed=31)
        .set_initializer(RandomInitializer(8, 5, seed=5))
        .set_algorithm(ga)
        .set_strategy(DirectStrategy(3))
        .set_termination(max_gen(1))
    )
    manager = CallbackManager()
    manager.register(
        PostAskEvent, lambda event: asks.append(event.candidates[:, 0].tolist())
    )
    optimizer.cbmanager = manager
    states = optimizer.iterate()
    next(states)
    if mode == "exception":
        with pytest.raises(ValueError, match="replacement post hook was called"):
            next(states)
        assert calls == ["initial", "replacement"]
        return
    next(states)
    assert calls[0] == "initial"
    assert calls.count("initial") == 1
    assert set(calls[1:]) == {"replacement"}
    first = asks[0]
    assert len(first) == 4
    if stage == "crossover":
        assert first[0] == first[1] == -2.0
        assert all(value != -2.0 for value in first[2:])
    else:
        assert first[0] == -2.0
        assert all(value != -2.0 for value in first[1:])


def _generator_hook(mode: str, draws: list[dict[str, Any]], replacement: Any) -> Any:
    """Return the post hook that replaces the generator on its first call."""

    def hook(values, parents_or_bounds, rng, ctx):
        del parents_or_bounds
        if mode == "exception" and rng is replacement:
            raise ValueError("the replacement generator reached the hook")
        draw = rng.random()
        if not draws:
            ctx.rng = replacement
        draws.append(
            {
                "hook_uses_replacement": rng is replacement,
                "ctx_uses_replacement": ctx.rng is replacement,
                "draw": draw,
            }
        )
        return np.full_like(values, draw)

    return hook


def _generator_ga(stage: str, hook: Any) -> GA:
    """Return a sequential GA whose crossover or mutation post hook is ``hook``."""
    crossover = CrossoverBLXAlpha(prob=0.0, alpha=0.4)
    mutation = MutationUniform(prob=0.0)
    if stage == "crossover":
        crossover = crossover.with_post(hook)
    else:
        mutation = mutation.with_post(hook)
    return GA(
        crossover=crossover,
        mutation=mutation,
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
        variation_execution="sequential",
    )


@pytest.mark.parametrize("stage", ["crossover", "mutation"])
def test_an_iterate_hook_that_replaces_the_generator_reaches_the_rest(
    stage: str,
) -> None:
    problem = _problem()
    draws: list[dict[str, Any]] = []
    replacement = np.random.default_rng(809)
    ga = _generator_ga(stage, _generator_hook("exception", draws, replacement))
    optimizer = (
        PublicOptimizer(problem, seed=31)
        .set_initializer(RandomInitializer(8, 5, seed=5))
        .set_algorithm(ga)
        .set_strategy(DirectStrategy(3))
        .set_termination(max_gen(1))
    )
    states = optimizer.iterate()
    next(states)
    with pytest.raises(ValueError, match="the replacement generator reached the hook"):
        next(states)
    assert len(draws) == 1
    assert draws[0]["hook_uses_replacement"] is False
    assert draws[0]["ctx_uses_replacement"] is True


@pytest.mark.parametrize("stage", ["crossover", "mutation"])
@pytest.mark.parametrize("mode", ["values", "exception"])
def test_a_public_ask_hook_that_replaces_the_generator_reaches_the_rest(
    stage: str, mode: str
) -> None:
    problem = _problem()
    draws: list[dict[str, Any]] = []
    asks: list[list[list[float]]] = []
    replacement = np.random.default_rng(809)
    ga = _generator_ga(stage, _generator_hook(mode, draws, replacement))
    optimizer = (
        PublicOptimizer(problem, seed=31)
        .set_initializer(RandomInitializer(8, 5, seed=5))
        .set_algorithm(ga)
        .set_strategy(DirectStrategy(3))
        .set_termination(max_gen(1))
    )
    iterator = optimizer.iterate()
    initial = next(iterator)

    def dispatch(event: Any) -> None:
        if isinstance(event, PostAskEvent):
            asks.append(event.candidates.tolist())

    state = StateStore().view((), context=initial, dispatch=dispatch)
    if mode == "exception":
        with pytest.raises(
            ValueError, match="the replacement generator reached the hook"
        ):
            ga.ask(ProposalRequest(n_offspring=3), state)
        assert len(draws) == 1
        assert draws[0]["hook_uses_replacement"] is False
        iterator.close()
        return
    proposal = ga.ask(ProposalRequest(n_offspring=3), state)
    assert draws[0]["hook_uses_replacement"] is False
    assert all(entry["hook_uses_replacement"] for entry in draws[1:])
    rows = proposal.candidates.get_array("x").tolist()
    assert len(asks) == 1
    assert len(asks[0]) == 4
    check = np.random.default_rng(809)
    check.random()
    if stage == "crossover":
        assert asks[0][0] == asks[0][1] == [draws[0]["draw"]] * 2
        assert asks[0][2] == asks[0][3] == [draws[1]["draw"]] * 2
        assert draws[1]["draw"] == check.random()
    else:
        for row, entry in zip(asks[0], draws):
            assert row == [entry["draw"]] * 2
        for entry in draws[1:]:
            assert entry["draw"] == check.random()
            check.random()
    assert rows == asks[0][:3]
    iterator.close()


class DrawingCrossover(Crossover):
    """Cross into the first parent and record the generator it drew from."""

    def __init__(self) -> None:
        super().__init__()
        self.generators: list[Any] = []

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del bounds
        generator = _operator_rng(self, rng)
        self.generators.append(generator)
        sample = parents_batch[:, :1, :]
        return np.repeat(sample, self.n_children, axis=1)


class DrawingMutation(Mutation):
    """Draw one number and return the candidates unchanged."""

    def __init__(self) -> None:
        super().__init__()
        self.generators: list[Any] = []

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del mutate_range
        generator = _operator_rng(self, rng)
        self.generators.append(generator)
        generator.random()
        return candidates_batch


class DrawingParentSelection(SequentialSelection):
    """Draw one number and select the configured parents."""

    def __init__(self) -> None:
        super().__init__()
        self.generators: list[Any] = []

    def select(self, population, n_pair, n_parents, rng=None, *, comparator):
        generator = _operator_rng(self, rng)
        self.generators.append(generator)
        generator.random()
        return super().select(
            population, n_pair, n_parents, rng=rng, comparator=comparator
        )


class DrawingSurvivorSelection(TruncationSelection):
    """Draw one number and truncate the merged pool."""

    def __init__(self) -> None:
        super().__init__()
        self.generators: list[Any] = []

    def select(self, pool, n_survivors, rng=None, *, comparator):
        generator = _operator_rng(self, rng)
        self.generators.append(generator)
        generator.random()
        return super().select(pool, n_survivors, rng=rng, comparator=comparator)


class CopyThenShift(Crossover):
    """Copy the first parent into the first child, then shift every later child."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.returned: list[np.ndarray] = []

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del bounds, rng
        self.calls += 1
        sample = parents_batch[:, :1, :]
        if self.calls == 1:
            rows = np.repeat(sample + 3.0, self.n_children, axis=1)
            rows[0, 0] = parents_batch[0, 0]
        else:
            rows = np.repeat(sample + 4.0, self.n_children, axis=1)
        self.returned.append(rows.reshape(-1, rows.shape[-1]).copy())
        return rows


def test_duplicate_offspring_are_regenerated_before_evaluation() -> None:
    problem = _problem()
    crossover = CopyThenShift()
    ga = GA(
        crossover=crossover,
        mutation=NoMutation(),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
        duplicate_elimination=DuplicateElimination(max_retries=1),
    )
    strategy = _direct_component(n_offspring=3, algorithm=ga._for_driver())
    evaluator = Recorder()
    runtime = _driven_runtime(
        problem,
        evaluator,
        strategy,
        initializer=EvaluatedRows(
            [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        ),
        trace=True,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        parents = np.asarray(runtime.optimization.published.population.get_array("x"))
        assert runtime.step() is StepStatus.ADVANCED
        assert crossover.calls == 2
        first, second = crossover.returned
        duplicates = [
            any(np.array_equal(row, parent) for parent in parents) for row in first[:3]
        ]
        assert duplicates == [True, False, False]
        evaluated = np.asarray(evaluator.requests[-1]["x"])
        assert np.array_equal(evaluated[0], second[0])
        assert np.array_equal(evaluated[1:], first[1:3])
        assert _role_calls(runtime, "algorithm") == ["ask", "tell"]
    finally:
        runtime.close()


def test_only_the_gate_draws_from_the_algorithm_generator() -> None:
    problem = _problem()
    crossover, mutation = DrawingCrossover(), DrawingMutation()
    parent_selection, survivor_selection = (
        DrawingParentSelection(),
        DrawingSurvivorSelection(),
    )
    ga = GA(
        crossover=crossover,
        mutation=mutation,
        parent_selection=parent_selection,
        survivor_selection=survivor_selection,
    )
    strategy = _direct_component(n_offspring=3, algorithm=ga._for_driver())
    runtime = _driven_runtime(problem, SerialEvaluator(), strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        algorithm_position = Position.parse("strategy.algorithm")
        algorithm_stream = runtime.streams.stream(algorithm_position)
        before = copy.deepcopy(algorithm_stream.bit_generator.state)
        assert runtime.step() is StepStatus.ADVANCED
        pairs = [
            (crossover, "crossover"),
            (mutation, "mutation"),
            (parent_selection, "parent_selection"),
            (survivor_selection, "survivor_selection"),
        ]
        for operator, name in pairs:
            stream = runtime.streams.stream(
                Position.parse(f"strategy.algorithm.{name}")
            )
            assert operator.generators
            assert all(generator is stream for generator in operator.generators)
            assert all(
                generator is not algorithm_stream for generator in operator.generators
            )
        replay = np.random.Generator(type(algorithm_stream.bit_generator)())
        replay.bit_generator.state = before
        replay.random(2)
        after = algorithm_stream.bit_generator.state
        assert {
            key: replay.bit_generator.state[key] for key in after if key != "has_uint32"
        } == {key: after[key] for key in after if key != "has_uint32"}
    finally:
        runtime.close()


# ------------------------------------------------ constraints and variation


class ClampHandler(ConstraintHandler):
    """Clamp every design vector to 0.5 and count the lifecycle calls."""

    def __init__(self) -> None:
        self.repairs = 0
        self.generation_ends = 0
        self.before: list[float] = []

    def compute_cv(self, constraints, x, g):
        return sum_violation(constraints, x, g)

    def repair(self, x, constraints, lb, ub):
        del constraints, lb, ub
        self.repairs += 1
        self.before.append(float(np.max(x)))
        return np.minimum(np.asarray(x, dtype=float), 0.5)

    def on_generation_end(self, gen, population):
        del gen, population
        self.generation_ends += 1


class BoostCrossover(Crossover):
    """Add one to the first parent of each group."""

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del bounds, rng
        boosted = parents_batch[:, :1, :] + 1.0
        return np.repeat(boosted, self.n_children, axis=1)


class BoostMutation(Mutation):
    """Add one to every candidate."""

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del mutate_range, rng
        return candidates_batch + 1.0


def test_a_constrained_generation_repairs_before_and_after_the_mutation() -> None:
    handler = ClampHandler()
    problem = _constrained_problem(handler)
    hooks = []
    crossover = BoostCrossover().with_post(
        lambda offspring, parents, rng, ctx=None: hooks.append("crossover") or offspring
    )
    mutation = BoostMutation().with_post(
        lambda candidates, mutate_range, rng, ctx=None: hooks.append("mutation")
        or candidates
    )
    strategy = _driven_strategy(problem, crossover=crossover, mutation=mutation)
    evaluator = Recorder()
    runtime = _driven_runtime(problem, evaluator, strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        evaluated = np.asarray(evaluator.requests[-1]["x"])
        assert evaluated.max() <= 0.5
        assert handler.repairs == 8
        assert max(handler.before[:4]) > 0.5
        assert max(handler.before[4:]) > 0.5
        assert handler.generation_ends == 0
        assert hooks[0:2] == ["crossover", "crossover"]
        assert hooks[2:] == ["mutation"] * 4
    finally:
        runtime.close()


# ----------------------------------------------------------- mixed variables


class RecordingIntegerCrossover(CrossoverIntegerSBX):
    """Record the bounds the integer crossover varies."""

    def __init__(self) -> None:
        super().__init__(prob=1.0, eta=20.0)
        self.bounds_seen: list[tuple[list[float], list[float]]] = []

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        lower, upper = bounds
        self.bounds_seen.append(
            (np.asarray(lower).tolist(), np.asarray(upper).tolist())
        )
        return super().crossover_batch(parents_batch, bounds, rng)


class RecordingCategoricalCrossover(CrossoverCategorical):
    """Record the bounds the categorical crossover varies and return zero."""

    def __init__(self) -> None:
        super().__init__(prob=1.0)
        self.bounds_seen: list[tuple[list[float], list[float]]] = []

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del rng
        lower, upper = bounds
        self.bounds_seen.append(
            (np.asarray(lower).tolist(), np.asarray(upper).tolist())
        )
        return np.zeros_like(parents_batch)


class ForcingCategoricalMutation(MutationCategorical):
    """Set every categorical variable to two and count the calls."""

    def __init__(self) -> None:
        super().__init__(prob=1.0, prob_var=1.0)
        self.calls: list[int] = []

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del mutate_range, rng
        self.calls.append(1)
        return np.full_like(candidates_batch, 2.0)


class ForcingIntegerMutation(MutationIntegerUniform):
    """Set every integer variable to two and count the calls."""

    def __init__(self) -> None:
        super().__init__(prob=1.0, prob_var=1.0)
        self.calls: list[int] = []

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del mutate_range, rng
        self.calls.append(1)
        return np.full_like(candidates_batch, 2.0)


class HoistedCrossover(Crossover):
    """Return each parent group above every upper bound."""

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del rng
        upper = np.asarray(bounds[1])
        shifted = parents_batch[:, :1, :] + upper + 10.0
        return np.repeat(shifted, self.n_children, axis=1)


@pytest.mark.parametrize("mode", ["batch", "sequential"])
def test_a_mixed_variable_run_varies_typed_bounds_and_repairs(mode: str) -> None:
    problem = _mixed_problem()
    integer_crossover = RecordingIntegerCrossover()
    categorical_crossover = RecordingCategoricalCrossover()
    integer_mutation = ForcingIntegerMutation()
    categorical_mutation = ForcingCategoricalMutation()
    ga = GA(
        crossover=HoistedCrossover(),
        mutation=NoMutation(),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
        integer_crossover=integer_crossover,
        integer_mutation=integer_mutation,
        categorical_crossover=categorical_crossover,
        categorical_mutation=categorical_mutation,
        variation_execution=mode,
    )
    strategy = _direct_component(n_offspring=3, algorithm=ga._for_driver())
    evaluator = Recorder()
    runtime = _driven_runtime(
        problem, evaluator, strategy, initializer=FixedRows(_mixed_rows())
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert integer_crossover.bounds_seen[0] == ([-3.0], [3.0])
        assert categorical_crossover.bounds_seen[0] == ([0.0], [2.0])
        evaluated = np.asarray(evaluator.requests[-1]["x"])
        assert evaluated.shape == (3, 3)
        assert np.allclose(evaluated[:, 0], 2.0)
        assert integer_mutation.calls
        assert np.allclose(evaluated[:, 1], 2.0)
        assert categorical_mutation.calls
        assert np.allclose(evaluated[:, 2], 2.0)
    finally:
        runtime.close()


def _mixed_rows() -> list[list[float]]:
    return [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.5, -1.0, 2.0],
        [1.5, 2.0, 0.0],
        [-1.0, -2.0, 1.0],
    ]


def test_a_changed_crossover_probability_gates_the_next_proposal() -> None:
    problem = _problem()
    evaluator = Recorder()
    strategy = _driven_strategy(
        problem, crossover=AverageCrossover(), mutation=NoMutation()
    )
    runtime = _driven_runtime(problem, evaluator, strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        parents = np.asarray(runtime.optimization.published.population.get_array("x"))
        runtime.request(
            SetParameter(Position.parse("strategy.algorithm.crossover"), "prob", 0.0)
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert strategy.algorithm.crossover.prob == 0.0
        offspring = np.asarray(evaluator.requests[-1]["x"])
        assert offspring.shape == (3, DIM)
        assert np.allclose(offspring, parents[:3])
    finally:
        runtime.close()


class WatchingParentSelection(SequentialSelection):
    """Record the comparator each parent selection receives."""

    def __init__(self) -> None:
        super().__init__()
        self.comparators: list[Any] = []

    def select(self, population, n_pair, n_parents, rng=None, *, comparator):
        self.comparators.append(comparator)
        return super().select(
            population, n_pair, n_parents, rng=rng, comparator=comparator
        )


class WatchingSurvivorSelection(TruncationSelection):
    """Record the comparator each survivor selection receives."""

    def __init__(self) -> None:
        super().__init__()
        self.comparators: list[Any] = []

    def select(self, pool, n_survivors, rng=None, *, comparator):
        self.comparators.append(comparator)
        return super().select(pool, n_survivors, rng=rng, comparator=comparator)


def test_the_root_lends_one_comparator_to_selections_and_feedback() -> None:
    problem = _problem()
    parent_selection = WatchingParentSelection()
    survivor_selection = WatchingSurvivorSelection()
    builder = WatchBuilder()
    ga = GA(
        crossover=AverageCrossover(),
        mutation=ShiftMutation(),
        parent_selection=parent_selection,
        survivor_selection=survivor_selection,
    )
    strategy = _direct_component(
        n_offspring=3,
        algorithm=ga._for_driver(),
        feedback_builder=builder,
    )
    runtime = _driven_runtime(problem, SerialEvaluator(), strategy)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert parent_selection.comparators
        assert survivor_selection.comparators
        assert builder.calls[0]["comparator"] is runtime.optimization.root.comparator
        for comparator in (
            *parent_selection.comparators,
            *survivor_selection.comparators,
        ):
            assert comparator is runtime.optimization.root.comparator
    finally:
        runtime.close()

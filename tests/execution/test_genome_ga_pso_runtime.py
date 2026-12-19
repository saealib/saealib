"""The genome algorithm and the particle swarm on a driven run."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from test_driver import ScriptedEvaluator

from saealib import (
    GA,
    CrossoverBLXAlpha,
    MutationUniform,
    SequentialSelection,
    TournamentSelection,
    TruncationSelection,
)
from saealib._observations import TRUE
from saealib.algorithms.base import _AlgorithmComponent, algorithm_context
from saealib.algorithms.genome_ga import GenomeGA, _GenomeGAComponent
from saealib.algorithms.pso import PSO, _particle_columns, _PSOComponent
from saealib.component.base import Component
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driver import _Runtime
from saealib.execution.driving import Optimizer, StepStatus
from saealib.execution.evaluator import EvaluationResult, SerialEvaluator
from saealib.execution.initializer import GenomeInitializer, RandomInitializer
from saealib.execution.ledger import EvaluationPlan as LedgerEvaluationPlan
from saealib.execution.ledger import PlannedEvaluation
from saealib.operators import OrderCrossover, SequenceMutation, SwapMutation
from saealib.operators._rng import _operator_rng
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.policies.evaluation import _EvaluationPlannerComponent
from saealib.policies.feedback import (
    OBJECTIVE_SOURCE_CODES,
    NoFeedback,
    TrueOnlyFeedback,
)
from saealib.population import Population, PopulationAttribute
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem import Problem
from saealib.problem.constraint import (
    ConstraintHandler,
    InequalityConstraint,
    sum_violation,
)
from saealib.space import ObjectSpace, PermutationSpace, SequenceSpace
from saealib.space.space import RepresentationSpec
from saealib.strategies.direct import DirectStrategy, _direct_component
from saealib.termination import max_gen
from saealib.variables import CategoricalVariable, IntegerVariable

DIM = 2
LOWER = [-5.0, -5.0]
UPPER = [5.0, 5.0]

# ------------------------------------------------------------------ problems


def _sphere(x: Any) -> np.ndarray:
    return np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))])


def _tour(values: Any) -> np.ndarray:
    return np.asarray([sum((index + 1) * value for index, value in enumerate(values))])


def _sphere_problem(n_obj: int = 1) -> Problem:
    return Problem(
        func=lambda x: np.repeat(_sphere(x), n_obj),
        dim=DIM,
        n_obj=n_obj,
        direction=np.array([-1.0] * n_obj),
        lb=LOWER,
        ub=UPPER,
    )


def _categorical_problem() -> Problem:
    return Problem(
        func=_sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            CategoricalVariable(["red", "green"]),
            CategoricalVariable(["red", "green"]),
        ],
    )


def _mixed_problem() -> Problem:
    return Problem(
        func=_sphere,
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            IntegerVariable(-3, 3),
            IntegerVariable(-3, 3),
            IntegerVariable(-3, 3),
        ],
    )


def _permutation_problem() -> Problem:
    space = PermutationSpace(7)
    return Problem(
        func=_tour, dim=space.dim, n_obj=1, direction=np.array([-1.0]), space=space
    )


def _tied_problem() -> Problem:
    space = PermutationSpace(4)
    return Problem(
        func=lambda g: np.asarray([float(int(np.sum(g)) % 2)]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def _object_problem() -> Problem:
    space = ObjectSpace(RepresentationSpec(kind="sequence"))
    return Problem(
        func=lambda g: np.asarray([1.0]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def _sequence_value(genome: Any) -> np.ndarray:
    return np.asarray([float(sum(genome))])


def _sequence_problem() -> Problem:
    space = SequenceSpace(tuple(range(8)), 2, 6)
    return Problem(
        func=_sequence_value,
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


def _particle_attributes(problem: Problem) -> list[Any]:
    """Return the standard dense columns plus the particle-state columns."""
    attributes = [
        PopulationAttribute("f", float, (problem.n_obj,), default=np.nan),
        PopulationAttribute("g", float, (problem.n_constraints,), default=0.0),
        PopulationAttribute("cv", float, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    return attributes + _particle_columns(problem)


# ---------------------------------------------------------------- components


def _genome_ga(crossover: Any = None, mutation: Any = None) -> GenomeGA:
    return GenomeGA(
        OrderCrossover() if crossover is None else crossover,
        SwapMutation() if mutation is None else mutation,
        SequentialSelection(),
        TruncationSelection(),
    )


def _genome_algorithm(problem: Problem, mutation: Any = None) -> Any:
    return _genome_ga(mutation=mutation)._for_driver()


def _failing_genome(problem: Problem) -> Any:
    """Return a driven genome algorithm component that can fail on request."""
    component = _genome_algorithm(problem)
    return _FailingGenomeGA(
        crossover=component.crossover,
        mutation=component.mutation,
        parent_selection=component.parent_selection,
        survivor_selection=component.survivor_selection,
    )


def _sequence_algorithm(problem: Problem) -> Any:
    return GenomeGA(
        _PairSwapCrossover(),
        SequenceMutation(alphabet=tuple(range(8)), min_length=2, max_length=6),
        SequentialSelection(),
        TruncationSelection(),
    )._for_driver()


def _swarm(problem: Problem, cls: type = _PSOComponent, **options: Any) -> Any:
    """Return a driven swarm of ``cls`` with the settings given to ``PSO``."""
    component = PSO(**options)._for_driver()
    if cls is _PSOComponent:
        return component
    return cls(
        w=component.w,
        c1=component.c1,
        c2=component.c2,
        v_max=component.v_max,
    )


def _strategy(algorithm: Any, n_offspring: int | None = 3, **options: Any) -> Any:
    return _direct_component(n_offspring=n_offspring, algorithm=algorithm, **options)


def _runtime(
    problem: Problem,
    evaluator: Any,
    strategy: Any,
    *,
    initializer: Any = None,
    termination: Any = None,
    **options: Any,
) -> _Runtime:
    root = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(8, 5) if initializer is None else initializer,
        termination=max_gen(2) if termination is None else termination,
    )
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(root, problem, evaluator, seed=5, **options)


def _settle(runtime: _Runtime) -> StepStatus:
    for _ in range(20):
        status = runtime.step()
        if status is not StepStatus.WAITING:
            return status
    raise AssertionError("the trial stayed open")


def _assert_problem_refused(
    problem: Problem, algorithm: Any, exception: type, match: str
) -> None:
    evaluator = ScriptedEvaluator()
    with pytest.raises(exception, match=match):
        _runtime(problem, evaluator, _strategy(algorithm))
    assert evaluator.submitted == []


class _PairSwapCrossover(OrderCrossover):
    """Return the parents of each group in swapped order."""

    def apply(self, parents: Any, rng: Any = None) -> Any:
        del rng
        swapped = np.arange(len(parents)).reshape(-1, 2)[:, ::-1]
        return parents.take(swapped.reshape(-1))


class _RepeatedGenomes(SwapMutation):
    """Return the first candidate row for every candidate."""

    def apply(self, candidates: Any, rng: Any = None) -> Any:
        del rng
        return candidates.take(np.zeros(len(candidates), dtype=np.intp))


class _RecordingParentsCrossover(OrderCrossover):
    """Record the parent genomes every crossover call receives."""

    def __init__(self) -> None:
        super().__init__()
        self.parents_seen: list[list[list[float]]] = []

    def apply(self, parents: Any, rng: Any = None) -> Any:
        self.parents_seen.append(_genome_rows(parents))
        return super().apply(parents, rng=rng)


class _NoChildrenCrossover(OrderCrossover):
    """Declare no children per crossover call."""

    n_children = 0


class _SingleChildCrossover(OrderCrossover):
    """Return the first parent of each group as its one child."""

    n_children = 1

    def apply(self, parents: Any, rng: Any = None) -> Any:
        del rng
        return parents.take(np.arange(len(parents))[::2])


class _SelfRngCrossover(OrderCrossover):
    """Draw from the ``rng`` argument and record the entry that ran."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[str] = []

    def crossover_genomes(
        self, parents: Any, *, n_pair: int, n_parents: int, rng: Any = None
    ) -> Any:
        del n_pair, n_parents
        assert rng is self.rng
        self.entries.append("crossover_genomes")
        offset = int(rng.integers(0, len(parents)))
        return parents.take(np.roll(np.arange(len(parents)), -offset))

    def apply(self, parents: Any, rng: Any = None) -> Any:
        self.entries.append("apply")
        return super().apply(parents, rng=rng)


class _SelfRngMutation(SwapMutation):
    """Draw from the ``rng`` argument and record the entries it receives."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[str] = []
        self.spaces: list[Any] = []

    def mutate_genomes(
        self, candidates: Any, *, rng: Any = None, space: Any = None
    ) -> Any:
        assert rng is self.rng
        self.entries.append("mutate_genomes")
        self.spaces.append(space)
        order = np.roll(
            np.arange(len(candidates)), -int(rng.integers(0, len(candidates)))
        )
        return candidates.take(order)

    def apply(self, candidates: Any, rng: Any = None) -> Any:
        self.entries.append("apply")
        return super().apply(candidates, rng=rng)


class _DuckCrossover:
    """Offer ``apply`` without being a component."""

    def apply(self, parents: Any, rng: Any = None) -> Any:
        del rng
        return parents


class _BareComponent(Component):
    """Carry no role of its own."""


class _LongCrossover(OrderCrossover):
    """Return sequences longer than the space allows."""

    def apply(self, parents: Any, rng: Any = None) -> Any:
        del rng
        return type(parents)([[0] * 9 for _ in range(len(parents))])


class _OneShort(_AlgorithmComponent):
    """Declare that every row is updated but return one candidate fewer."""

    _requires_full_population = True

    def __init__(self) -> None:
        self.rows = np.asarray([[0.1, 0.2]] * 4)

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": self.rows})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del population, offspring, feedback, comparator


class _ClampHandler(ConstraintHandler):
    """Clamp every design vector to 0.5 and count the repairs."""

    def __init__(self) -> None:
        self.repairs = 0

    def compute_cv(self, constraints, x, g):
        return sum_violation(constraints, x, g)

    def repair(self, x, constraints, lb, ub):
        del constraints, lb, ub
        self.repairs += 1
        return np.minimum(np.asarray(x, dtype=float), 0.5)


class _SplitPlanner(_EvaluationPlannerComponent):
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


class _ContractPlanner(_EvaluationPlannerComponent):
    """Return the plan a test builds from the candidate ids."""

    def __init__(self, build: Any) -> None:
        self.build = build

    def plan(self, candidates, acquisition):
        del acquisition
        return self.build(np.asarray(candidates.get_array("id"), dtype=np.int64))


def _slice_feedback(result: Any, index: slice) -> Any:
    """Return ``result`` with every aligned channel selected by ``index``."""
    return replace(
        result,
        candidate_ids=result.candidate_ids[index],
        f=result.f[index],
        g=None if result.g is None else result.g[index],
        cv=None if result.cv is None else result.cv[index],
        evaluated_mask=result.evaluated_mask[index],
        source=result.source[index],
    )


class _ContractFeedback(TrueOnlyFeedback):
    """Return the feedback a test builds from the successful rows and candidates."""

    def __init__(self, contract: Any) -> None:
        super().__init__()
        self.contract = contract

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
        return self.contract(result, candidates)


class _RecordingSwarm(_PSOComponent):
    """Record the generator state on both sides of every ask."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.entries: list[Any] = []
        self.exits: list[Any] = []

    def ask(self, population, archive, *, n_offspring, comparator):
        self.entries.append(copy.deepcopy(self.rng.bit_generator.state))
        candidates = super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )
        self.exits.append(copy.deepcopy(self.rng.bit_generator.state))
        return candidates


class _FailingSwarm(_PSOComponent):
    """Count the asks of a driven swarm and fail once where a test asks.

    The asks are kept in a list: the run journals component attribute writes, so
    an integer counter would be rolled back with the failed trial the test
    counts.
    """

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.asks: list[int] = []
        self.tells: list[list[int]] = []
        self.fail_ask: list[int] = []
        self.fail_tell: list[int] = []

    def ask(self, population, archive, *, n_offspring, comparator):
        self.asks.append(1)
        candidates = super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )
        if self.fail_ask:
            self.fail_ask.pop()
            raise RuntimeError("the swarm refused the generation")
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        self.tells.append(_ids(offspring))
        super().tell(population, offspring, feedback, comparator=comparator)
        if self.fail_tell:
            self.fail_tell.pop()
            raise RuntimeError("the swarm refused the feedback")


class _FailingGenomeGA(_GenomeGAComponent):
    """Count the tells of a driven genome algorithm and fail once where asked."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.tells: list[list[int]] = []
        self.fail_tell: list[int] = []

    def tell(self, population, offspring, feedback, *, comparator):
        self.tells.append(_ids(offspring))
        super().tell(population, offspring, feedback, comparator=comparator)
        if self.fail_tell:
            self.fail_tell.pop()
            raise RuntimeError("the genome algorithm refused the feedback")


class _HeldDelivery(ScriptedEvaluator):
    """Hold the delivery of the next submitted request until a test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.hold = False
        self.held: set[int] = set()
        self.released: set[int] = set()

    def submit(self, request, problem):
        handle = super().submit(request, problem)
        if self.hold:
            self.held.add(int(request.request_id))
        return handle

    def collect(self, handle, *, wait=True):
        request_id = int(handle.backend_token[0].request_id)
        if request_id in self.held and request_id not in self.released:
            return []
        return super().collect(handle, wait=wait)


class _NanRowEvaluator(ScriptedEvaluator):
    """Report the first row of a request without a finite objective if asked."""

    def __init__(self) -> None:
        super().__init__()
        self.nan = False

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        if not self.nan or not len(ids):
            return result
        values = np.array(result.f, copy=True)
        values[0] = np.nan
        return EvaluationResult(
            values, result.g, result.cv, candidate_ids=result.candidate_ids
        )


class _ReversedDelivery(ScriptedEvaluator):
    """Deliver the second request of a plan before the first."""

    def __init__(self) -> None:
        super().__init__()
        self.reverse = False
        self.held: int | None = None
        self.delivered: list[int] = []

    def collect(self, handle, *, wait=True):
        request_id = int(handle.backend_token[0].request_id)
        if self.reverse and self.held is None:
            self.held = request_id
            return []
        updates = super().collect(handle, wait=wait)
        if updates:
            self.delivered.append(request_id)
            if request_id == self.held:
                self.held = None
        return updates


def _ids(collection: Any) -> list[int]:
    return np.asarray(collection.get_array("id")).tolist()


def _rows(collection: Any, *names: str) -> dict[str, Any]:
    """Return the named columns as rounded lists, writing NaN as ``None``."""
    rows: dict[str, Any] = {}
    for name in names:
        values = np.asarray(collection.get_array(name))
        if values.dtype.kind == "f":
            values = np.round(values, 12)
            rows[name] = np.where(np.isnan(values), None, values).tolist()
        else:
            rows[name] = values.tolist()
    return rows


def _genome_rows(batch: Any) -> list[Any]:
    rows = batch.array if hasattr(batch, "array") else batch.items
    if isinstance(rows, np.ndarray):
        return np.asarray(rows, dtype=float).round(12).tolist()
    return [[float(item) for item in row] for row in rows]


def _request_rows(evaluator: Any) -> list[list[list[float]]]:
    return [_genome_rows(request.payload) for request in evaluator.submitted]


# --------------------------------------------------------- driven genome runs


def test_a_permutation_run_generates_three_children_for_two_generations() -> None:
    problem = _permutation_problem()
    runtime = _runtime(
        problem,
        SerialEvaluator(),
        _strategy(_genome_algorithm(problem)),
        initializer=GenomeInitializer(8, 5),
    )
    records: list[dict[str, Any]] = []
    try:
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
            records.append(
                {
                    "fe": runtime.ledger.charged,
                    "gen": runtime.optimization.gen,
                    "decision_count": runtime.optimization.decision_count,
                    "rows": len(runtime.optimization.published.population),
                }
            )
        assert [record["fe"] for record in records] == [8, 11, 14]
        assert [record["gen"] for record in records] == [0, 1, 2]
        assert [record["decision_count"] for record in records] == [0, 1, 2]
        assert [record["rows"] for record in records] == [5, 5, 5]
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        published = runtime.optimization.published
        for collection in (
            published.population,
            published.archive,
            published.pareto_archive,
        ):
            assert problem.space.validate(collection.genomes).valid
            values = np.asarray(
                [
                    _tour(row)
                    for row in (
                        collection.genomes.array
                        if hasattr(collection.genomes, "array")
                        else collection.genomes.items
                    )
                ]
            )
            np.testing.assert_array_equal(collection.get_array("f"), values)
        assert problem.space.services.get("FeatureEncoder") is None
    finally:
        runtime.close()


def test_a_variable_length_sequence_run_generates_two_generations() -> None:
    problem = _sequence_problem()
    algorithm = _sequence_algorithm(problem)
    runtime = _runtime(
        problem,
        SerialEvaluator(),
        _strategy(algorithm),
        initializer=GenomeInitializer(8, 5),
    )
    seen: list[tuple[int, int, int]] = []
    try:
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
            seen.append(
                (
                    runtime.ledger.charged,
                    runtime.optimization.gen,
                    runtime.optimization.decision_count,
                )
            )
        assert seen == [(8, 0, 0), (11, 1, 1), (14, 2, 2)]
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert problem.space.validate(collection.genomes).valid
    finally:
        runtime.close()


def _genome_rows_by_id(collection: Any) -> dict[int, tuple[Any, Any]]:
    """Return the genome and objective value of every row, keyed by candidate id."""
    return {
        candidate: (genome, value)
        for candidate, genome, value in zip(
            _ids(collection),
            _genome_rows(collection.genomes),
            np.asarray(collection.get_array("f")).tolist(),
        )
    }


@pytest.mark.parametrize("space_kind", ["permutation", "sequence"])
def test_every_published_row_maps_a_genome_to_its_value_and_its_id(
    space_kind: str,
) -> None:
    if space_kind == "permutation":
        problem = _permutation_problem()
        algorithm = _genome_algorithm(problem)

        def value_of(genome: Any) -> list[float]:
            return _tour(genome).tolist()

    else:
        problem = _sequence_problem()
        algorithm = _sequence_algorithm(problem)

        def value_of(genome: Any) -> list[float]:
            return _sequence_value(genome).tolist()

    runtime = _runtime(
        problem,
        SerialEvaluator(),
        _strategy(algorithm),
        initializer=GenomeInitializer(8, 5),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        published = runtime.optimization.published
        population = _genome_rows_by_id(published.population)
        archive = _genome_rows_by_id(published.archive)
        pareto = _genome_rows_by_id(published.pareto_archive)
        for candidate, (genome, value) in population.items():
            assert (genome, value) in archive.values()
            for rows in (archive, pareto):
                if candidate in rows:
                    assert rows[candidate] == (genome, value)
        for collection in (archive, pareto):
            for genome, value in collection.values():
                assert value == value_of(genome)
        for name in ("archive", "pareto_archive"):
            genomes = _genome_rows(getattr(published, name).genomes)
            assert len(set(map(tuple, genomes))) == len(genomes)
    finally:
        runtime.close()


def test_repeated_genomes_are_billed_under_separate_ids_and_kept_once() -> None:
    problem = _permutation_problem()
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(_genome_algorithm(problem, mutation=_RepeatedGenomes())),
        initializer=GenomeInitializer(8, 5),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 11
        request = evaluator.submitted[1]
        billed = [int(value) for value in request.candidate_ids]
        genomes = _genome_rows(request.payload)
        assert len(billed) == 3
        assert len({tuple(row) for row in genomes}) == 1
        archive = runtime.optimization.published.archive
        matching = [
            candidate
            for candidate, genome in zip(_ids(archive), _genome_rows(archive.genomes))
            if tuple(genome) == tuple(genomes[0])
        ]
        assert matching == [min(billed)]
        assert len(runtime.optimization.published.population) == 5
    finally:
        runtime.close()


def test_a_remaining_budget_of_one_evaluates_one_child() -> None:
    problem = _permutation_problem()
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(_genome_algorithm(problem)),
        initializer=GenomeInitializer(8, 5),
        hard_max_fe=9,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [8, 1]
        assert runtime.ledger.charged == 9
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
    finally:
        runtime.close()


def test_operators_a_driven_genome_algorithm_cannot_vary_with_are_refused() -> None:
    with pytest.raises(ConfigurationError, match="'crossover' position"):
        _genome_ga(crossover=_DuckCrossover())._for_driver()
    with pytest.raises(ConfigurationError, match="'crossover' position"):
        _genome_ga(crossover=_BareComponent())._for_driver()
    with pytest.raises(ConfigurationError, match="offers neither"):
        _genome_ga(crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4))._for_driver()
    with pytest.raises(ConfigurationError, match="'mutation' position"):
        _genome_ga(mutation=_BareComponent())._for_driver()
    with pytest.raises(ConfigurationError, match="offers neither"):
        GenomeGA(
            OrderCrossover(),
            MutationUniform(prob_var=0.5),
            SequentialSelection(),
            TruncationSelection(),
        )._for_driver()
    with pytest.raises(ConfigurationError, match="'parent_selection' position"):
        GenomeGA(
            OrderCrossover(),
            SwapMutation(),
            _BareComponent(),
            TruncationSelection(),
        )._for_driver()
    with pytest.raises(ConfigurationError, match="'survivor_selection' position"):
        GenomeGA(
            OrderCrossover(),
            SwapMutation(),
            SequentialSelection(),
            _BareComponent(),
        )._for_driver()


def test_a_space_without_a_genome_codec_is_refused_before_initial_evaluation() -> None:
    _assert_problem_refused(
        _object_problem(),
        _genome_ga()._for_driver(),
        ConfigurationError,
        "GenomeCodec",
    )
    space = PermutationSpace(4)
    space.services.register("GenomeCodec", object())
    problem = Problem(
        func=_tour, dim=space.dim, n_obj=1, direction=np.array([-1.0]), space=space
    )
    _assert_problem_refused(
        problem,
        _genome_ga()._for_driver(),
        ConfigurationError,
        "no encode method",
    )
    problem = _permutation_problem()
    problem.space.services.register("GenomeCodec", None)
    _assert_problem_refused(
        problem,
        _genome_algorithm(problem),
        ConfigurationError,
        "no encode method",
    )


# ----------------------------------------------------------- driven swarm runs


def test_a_swarm_generates_one_generation_of_five_particles_per_step() -> None:
    problem = _sphere_problem()
    evaluator = SerialEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(_swarm(problem), n_offspring=3),
    )
    records: list[dict[str, Any]] = []
    try:
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
            records.append(
                {
                    "fe": runtime.ledger.charged,
                    "gen": runtime.optimization.gen,
                    "decision_count": runtime.optimization.decision_count,
                    "rows": len(runtime.optimization.published.population),
                    "ids": _ids(runtime.optimization.published.population),
                }
            )
        assert [record["fe"] for record in records] == [8, 13, 18]
        assert [record["gen"] for record in records] == [0, 1, 2]
        assert [record["decision_count"] for record in records] == [0, 1, 2]
        assert [record["rows"] for record in records] == [5, 5, 5]
        assert records[1]["ids"] == [8, 9, 10, 11, 12]
        assert records[2]["ids"] == [13, 14, 15, 16, 17]
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_remaining_budget_below_the_swarm_size_ends_with_an_empty_proposal() -> None:
    problem = _sphere_problem()
    swarm = _swarm(problem, cls=_FailingSwarm)
    evaluated: list[list[int]] = []

    def plan(ids: np.ndarray) -> Any:
        evaluated.append(ids.tolist())
        return LedgerEvaluationPlan.of(ids)

    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(swarm, n_offspring=3, evaluation_planner=_ContractPlanner(plan)),
        hard_max_fe=12,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = _swarm_state(runtime)
        allocated = runtime.allocator.next_value
        assert len(evaluator.submitted) == 1
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert _swarm_state(runtime) == before
        assert swarm.asks == []
        assert evaluated == []
        assert runtime.allocator.next_value == allocated == 8
        assert len(evaluator.submitted) == 1
        assert runtime.ledger.charged == 8
    finally:
        runtime.close()


def test_a_remaining_budget_of_the_swarm_size_completes_a_generation() -> None:
    problem = _sphere_problem()
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(_swarm(problem), n_offspring=3),
        hard_max_fe=13,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [8, 5]
        assert runtime.ledger.charged == 13
        assert (runtime.optimization.gen, runtime.optimization.decision_count) == (1, 1)
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert len(evaluator.submitted) == 2
    finally:
        runtime.close()


@pytest.mark.parametrize("fault", ["missing", "empty", "unknown"])
def test_a_plan_that_does_not_cover_the_swarm_is_refused_before_issuing(
    fault: str,
) -> None:
    """Refuse a plan whose evaluated rows are not exactly the swarm's rows.

    A plan that repeats a candidate is refused by ``PlannedEvaluation`` and
    ``EvaluationPlan`` themselves, before a strategy sees it.
    """
    problem = _sphere_problem()
    evaluator = ScriptedEvaluator()

    def build(ids: np.ndarray) -> Any:
        if fault == "missing":
            return LedgerEvaluationPlan.of(ids[:-1])
        if fault == "empty":
            return LedgerEvaluationPlan()
        return LedgerEvaluationPlan.of(np.append(ids[:-1], ids.max() + 1))

    runtime = _runtime(
        problem,
        evaluator,
        _strategy(_swarm(problem), evaluation_planner=_ContractPlanner(build)),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="evaluated row per candidate"):
            runtime.step()
        assert len(evaluator.submitted) == 1
        assert runtime.ledger.charged == 8
    finally:
        runtime.close()


def test_a_split_plan_with_a_reversed_builder_keeps_the_particle_order() -> None:
    problem = _sphere_problem()
    returned: list[list[int]] = []

    def reverse(result: Any, _candidates: Any) -> Any:
        reversed_result = _slice_feedback(result, slice(None, None, -1))
        returned.append(
            np.asarray(reversed_result.candidate_ids, dtype=np.int64).tolist()
        )
        return reversed_result

    builder = _ContractFeedback(reverse)
    evaluator = _ReversedDelivery()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(
            _swarm(problem),
            evaluation_planner=_SplitPlanner(),
            feedback_builder=builder,
        ),
    )
    plain = _runtime(problem, ScriptedEvaluator(), _strategy(_swarm(problem)))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert plain.step() is StepStatus.ADVANCED
        evaluator.reverse = True
        for _ in range(2):
            assert _settle(runtime) is StepStatus.ADVANCED
            assert plain.step() is StepStatus.ADVANCED
            assert _rows(
                runtime.optimization.published.population, "id", "x", "f"
            ) == _rows(plain.optimization.published.population, "id", "x", "f")
            assert _rows(
                runtime.optimization.published.population, "velocity", "pbest_x"
            ) == _rows(plain.optimization.published.population, "velocity", "pbest_x")
        assert returned == [[12, 11, 10, 9, 8], [17, 16, 15, 14, 13]]
        assert evaluator.delivered == [1, 3, 2, 5, 4]
    finally:
        runtime.close()
        plain.close()


# ------------------------------------------------------------- swarm feedback


def _swarm_population(runtime: _Runtime) -> dict[str, Any]:
    """Return the particle state of the working population."""
    return _rows(
        runtime.optimization.published.population,
        "id",
        "x",
        "f",
        "velocity",
        "pbest_x",
        "pbest_f",
        "pbest_cv",
    )


def _swarm_state(runtime: _Runtime) -> dict[str, Any]:
    """Return the particle state, both archives and the generation counters."""
    return {
        "population": _swarm_population(runtime),
        "archive": _rows(runtime.optimization.published.archive, "id", "x", "f"),
        "pareto": _rows(runtime.optimization.published.pareto_archive, "id", "x", "f"),
        "counters": (runtime.optimization.gen, runtime.optimization.decision_count),
    }


def _archive_genomes(runtime: _Runtime) -> list[tuple[float, ...]]:
    """Return the archived genomes of a genome-valued run."""
    return [
        tuple(row)
        for row in _genome_rows(runtime.optimization.published.archive.genomes)
    ]


def _submitted_genomes(evaluator: Any, index: int = -1) -> list[tuple[float, ...]]:
    """Return the candidate genomes of one submitted request."""
    return [tuple(row) for row in _genome_rows(evaluator.submitted[index].payload)]


def _expected_velocity(
    population: Any,
    *,
    w: float,
    c1: float,
    c2: float,
    v_max: float | None,
    rng_state: Any,
) -> np.ndarray:
    """Return the velocity the next ask must keep from a published swarm."""
    x = np.asarray(population.get_array("x"), dtype=float)
    v = np.asarray(population.get_array("velocity"), dtype=float)
    pbest_x = np.asarray(population.get_array("pbest_x"), dtype=float)
    pbest_f = np.asarray(population.get_array("pbest_f"), dtype=float)
    pbest_cv = np.asarray(population.get_array("pbest_cv"), dtype=float)
    uninitialised = np.isnan(pbest_f).any(axis=-1)
    pbest_x = pbest_x.copy()
    pbest_x[uninitialised] = x[uninitialised]
    pbest_f = pbest_f.copy()
    pbest_f[uninitialised] = np.asarray(population.get_array("f"), dtype=float)[
        uninitialised
    ]
    pbest_cv = pbest_cv.copy()
    pbest_cv[uninitialised] = np.asarray(population.get_array("cv"), dtype=float)[
        uninitialised
    ]
    leader = pbest_x[int(np.lexsort((pbest_f[:, 0], pbest_cv))[0])]
    generator = np.random.default_rng()
    generator.bit_generator.state = copy.deepcopy(rng_state)
    r1 = generator.uniform(0.0, 1.0, size=x.shape)
    r2 = generator.uniform(0.0, 1.0, size=x.shape)
    velocity = w * v + c1 * r1 * (pbest_x - x) + c2 * r2 * (leader - x)
    if v_max is not None:
        velocity = np.clip(velocity, -v_max, v_max)
    return velocity


def _expected_positions(
    population: Any, *, w: float, c1: float, c2: float, rng_state: Any
) -> np.ndarray:
    """Return the positions the next ask must write from a published swarm."""
    x = np.asarray(population.get_array("x"), dtype=float)
    return x + _expected_velocity(
        population, w=w, c1=c1, c2=c2, v_max=None, rng_state=rng_state
    )


def test_a_failed_terminal_row_leaves_the_swarm_and_keeps_the_true_values() -> None:
    problem = _sphere_problem()
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(_swarm(problem), evaluation_planner=_SplitPlanner()),
        hard_max_fe=13,
        on_failure="skip",
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = _swarm_population(runtime)
        evaluator.script[3] = [("fail", 0)]
        assert runtime.step() is StepStatus.ADVANCED
        assert _swarm_population(runtime) == before
        assert (runtime.optimization.gen, runtime.optimization.decision_count) == (1, 1)
        assert runtime.ledger.charged == 13
        succeeded = set(int(value) for value in evaluator.submitted[1].candidate_ids)
        failed = set(int(value) for value in evaluator.submitted[2].candidate_ids)
        assert (len(succeeded), len(failed)) == (3, 2)
        archived_ids = set(
            int(value)
            for value in runtime.optimization.published.archive.get_array("id")
        )
        assert len(succeeded & archived_ids) == 2
        assert failed.isdisjoint(archived_ids)
        archived = _archive_genomes(runtime)
        for genome in _submitted_genomes(evaluator, 1):
            assert genome in archived
    finally:
        runtime.close()


@pytest.mark.parametrize("builder", ["subset", "none"])
def test_a_builder_that_returns_less_than_the_swarm_leaves_it_unchanged(
    builder: str,
) -> None:
    problem = _sphere_problem()
    feedback = (
        _ContractFeedback(
            lambda result, _candidates: _slice_feedback(result, slice(0, -1))
        )
        if builder == "subset"
        else NoFeedback()
    )
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(_swarm(problem), feedback_builder=feedback),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = _swarm_population(runtime)
        assert runtime.step() is StepStatus.ADVANCED
        assert _swarm_population(runtime) == before
        assert (runtime.optimization.gen, runtime.optimization.decision_count) == (1, 1)
        assert runtime.ledger.charged == 13
        archived = set(_archive_genomes(runtime))
        for genome in _submitted_genomes(evaluator):
            assert genome in archived
    finally:
        runtime.close()


@pytest.mark.parametrize("wrong_id", ["unknown", "failed_row"])
def test_a_short_feedback_with_an_unevaluated_id_is_refused(wrong_id: str) -> None:
    problem = _sphere_problem()
    swarm = _swarm(problem, cls=_FailingSwarm)
    evaluator = ScriptedEvaluator()

    def build(result: Any, candidates: Any) -> Any:
        row = _slice_feedback(result, slice(0, 1))
        if wrong_id == "unknown":
            return replace(row, candidate_ids=np.asarray([999]))
        return replace(row, candidate_ids=np.asarray(candidates.get_array("id")[-1:]))

    runtime = _runtime(
        problem,
        evaluator,
        _strategy(
            swarm,
            evaluation_planner=_SplitPlanner() if wrong_id == "failed_row" else None,
            feedback_builder=_ContractFeedback(build),
        ),
        hard_max_fe=13,
        on_failure="skip",
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = _swarm_state(runtime)
        if wrong_id == "failed_row":
            evaluator.script[3] = [("fail", 0)]
        with pytest.raises(ValidationError, match="did not evaluate"):
            runtime.step()
        assert swarm.tells == []
        assert _swarm_state(runtime) == before
    finally:
        runtime.close()


def test_a_completed_row_without_a_finite_value_leaves_the_swarm() -> None:
    problem = _sphere_problem()
    evaluator = _NanRowEvaluator()
    swarm = _swarm(problem, cls=_FailingSwarm)
    runtime = _runtime(problem, evaluator, _strategy(swarm))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = _swarm_population(runtime)
        evaluator.nan = True
        assert runtime.step() is StepStatus.ADVANCED
        assert _swarm_population(runtime) == before
        assert (runtime.optimization.gen, runtime.optimization.decision_count) == (1, 1)
        assert swarm.tells == []
        evaluator.nan = False
        assert runtime.step() is StepStatus.ADVANCED
        assert swarm.tells == [[13, 14, 15, 16, 17]]
        assert (runtime.optimization.gen, runtime.optimization.decision_count) == (2, 2)
        assert _ids(runtime.optimization.published.population) == [13, 14, 15, 16, 17]
    finally:
        runtime.close()


# ------------------------------------------------------------- swarm recovery


def test_an_ask_failure_after_drawing_restores_the_swarm_and_retries_identically() -> (
    None
):
    problem = _sphere_problem()
    failing = _swarm(problem, cls=_FailingSwarm)
    failing_evaluator = ScriptedEvaluator()
    failing_runtime = _runtime(problem, failing_evaluator, _strategy(failing))
    plain_evaluator = ScriptedEvaluator()
    plain_runtime = _runtime(problem, plain_evaluator, _strategy(_swarm(problem)))
    try:
        assert failing_runtime.step() is StepStatus.ADVANCED
        assert plain_runtime.step() is StepStatus.ADVANCED
        before = _swarm_state(failing_runtime)
        failing.fail_ask.append(1)
        with pytest.raises(RuntimeError):
            failing_runtime.step()
        assert _swarm_state(failing_runtime) == before
        assert len(failing.asks) == 1
        assert failing_runtime.ledger.charged == 8
        assert failing_runtime.step() is StepStatus.ADVANCED
        assert plain_runtime.step() is StepStatus.ADVANCED
        assert _swarm_state(failing_runtime) == _swarm_state(plain_runtime)
        assert _request_rows(failing_evaluator) == _request_rows(plain_evaluator)
    finally:
        failing_runtime.close()
        plain_runtime.close()


def test_a_tell_failure_after_updating_restores_the_swarm_and_reuses_the_plan() -> None:
    problem = _sphere_problem()
    failing = _swarm(problem, cls=_FailingSwarm)
    failing_evaluator = ScriptedEvaluator()
    runtime = _runtime(problem, failing_evaluator, _strategy(failing), hard_max_fe=13)
    plain_evaluator = ScriptedEvaluator()
    plain_runtime = _runtime(
        problem, plain_evaluator, _strategy(_swarm(problem)), hard_max_fe=13
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert plain_runtime.step() is StepStatus.ADVANCED
        before = _swarm_state(runtime)
        failing.fail_tell.append(1)
        with pytest.raises(RuntimeError):
            runtime.step()
        assert _swarm_state(runtime) == before
        assert runtime.ledger.charged == 13
        assert failing.tells == [[8, 9, 10, 11, 12]]
        assert len(failing_evaluator.submitted) == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert plain_runtime.step() is StepStatus.ADVANCED
        assert _swarm_state(runtime) == _swarm_state(plain_runtime)
        assert failing.tells == [[8, 9, 10, 11, 12], [8, 9, 10, 11, 12]]
        assert [int(request.request_id) for request in failing_evaluator.submitted] == [
            int(request.request_id) for request in plain_evaluator.submitted
        ]
        assert runtime.ledger.charged == plain_runtime.ledger.charged == 13
    finally:
        runtime.close()
        plain_runtime.close()


def test_a_genome_tell_failure_retries_the_same_request_with_one_billing() -> None:
    problem = _permutation_problem()
    failing = _failing_genome(problem)
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(failing),
        initializer=GenomeInitializer(8, 5),
        hard_max_fe=11,
    )
    plain_evaluator = ScriptedEvaluator()
    plain = _runtime(
        problem,
        plain_evaluator,
        _strategy(_genome_algorithm(problem)),
        initializer=GenomeInitializer(8, 5),
        hard_max_fe=11,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert plain.step() is StepStatus.ADVANCED
        before = _rows(runtime.optimization.published.population, "id", "f")
        failing.fail_tell.append(1)
        with pytest.raises(RuntimeError):
            runtime.step()
        assert _rows(runtime.optimization.published.population, "id", "f") == before
        assert runtime.ledger.charged == 11
        assert len(evaluator.submitted) == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert plain.step() is StepStatus.ADVANCED
        assert _rows(runtime.optimization.published.population, "id", "f") == _rows(
            plain.optimization.published.population, "id", "f"
        )
        assert [int(request.request_id) for request in evaluator.submitted] == [
            int(request.request_id) for request in plain_evaluator.submitted
        ]
        assert runtime.ledger.charged == plain.ledger.charged == 11
        assert failing.tells == [[8, 9, 10], [8, 9, 10]]
    finally:
        runtime.close()
        plain.close()


# --------------------------------------------------------- swarm replacements


def test_replacing_the_swarm_while_waiting_lands_after_the_open_plan() -> None:
    problem = _sphere_problem()
    evaluator = _HeldDelivery()
    first = _swarm(problem, cls=_FailingSwarm)
    strategy = _strategy(first)
    runtime = _runtime(problem, evaluator, strategy)
    second = _swarm(problem, cls=_FailingSwarm, w=0.0)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        evaluator.hold = True
        assert runtime.step() is StepStatus.WAITING
        strategy.pending.algorithm = second
        evaluator.released.add(int(evaluator.submitted[-1].request_id))
        assert _settle(runtime) is StepStatus.ADVANCED
        assert (len(first.asks), len(second.asks)) == (1, 0)
        assert runtime.configuration_version == version
        evaluator.hold = False
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.configuration_version > version
        assert (len(first.asks), len(second.asks)) == (1, 1)
        assert _ids(runtime.optimization.published.population) == [13, 14, 15, 16, 17]
    finally:
        runtime.close()


def _staged_swarm_run(problem: Problem, change: Any) -> _Runtime:
    """Return a run whose swarm is changed while the first generation waits."""
    evaluator = _HeldDelivery()
    runtime = _runtime(
        problem, evaluator, _strategy(_swarm(problem, cls=_RecordingSwarm))
    )
    assert runtime.step() is StepStatus.ADVANCED
    evaluator.hold = True
    assert runtime.step() is StepStatus.WAITING
    change(runtime)
    evaluator.released.add(int(evaluator.submitted[-1].request_id))
    assert _settle(runtime) is StepStatus.ADVANCED
    evaluator.hold = False
    return runtime


def test_a_swarm_of_the_same_schema_keeps_the_particle_state() -> None:
    problem = _sphere_problem()
    replacement = _swarm(problem, cls=_RecordingSwarm, w=0.0)

    def replace_swarm(runtime: _Runtime) -> None:
        runtime.optimization.root.strategy.pending.algorithm = replacement

    runtime = _staged_swarm_run(problem, replace_swarm)
    evaluator = runtime.evaluator
    try:
        vehicle = runtime.optimization.published.population
        carried_pbest_f = _rows(vehicle, "pbest_f")["pbest_f"]
        assert np.all(np.isfinite(vehicle.get_array("pbest_f")))
        assert runtime.step() is StepStatus.ADVANCED
        assert len(replacement.entries) == 1
        assert replacement.exits[0] != replacement.entries[0]
        expected = _expected_positions(
            vehicle, w=0.0, c1=1.5, c2=1.5, rng_state=replacement.entries[0]
        )
        np.testing.assert_allclose(
            np.asarray(evaluator.submitted[-1].payload.array), expected
        )
        assert (
            _rows(runtime.optimization.published.population, "pbest_f")["pbest_f"]
            != carried_pbest_f
        )
    finally:
        runtime.close()


def test_an_inertia_weight_set_while_waiting_takes_effect_at_the_next_ask() -> None:
    problem = _sphere_problem()
    position = Position.parse("strategy.algorithm")
    changed = _staged_swarm_run(
        problem, lambda runtime: runtime.request(SetParameter(position, "w", 0.0))
    )
    plain = _staged_swarm_run(problem, lambda runtime: None)
    changed_algorithm = changed.optimization.root.strategy.algorithm
    plain_algorithm = plain.optimization.root.strategy.algorithm
    try:
        vehicle = changed.optimization.published.population
        assert _rows(vehicle, "x", "velocity", "pbest_f") == _rows(
            plain.optimization.published.population, "x", "velocity", "pbest_f"
        )
        assert (changed_algorithm.w, plain_algorithm.w) == (0.7, 0.7)
        version = changed.configuration_version
        with pytest.raises(ConfigurationError, match="does not declare 'c1' settable"):
            changed.request(SetParameter(position, "c1", 0.9))
        assert changed.step() is StepStatus.ADVANCED
        assert plain.step() is StepStatus.ADVANCED
        assert changed.configuration_version == version
        assert changed_algorithm.w == 0.0
        assert changed_algorithm.entries[-1] == plain_algorithm.entries[-1]
        assert changed_algorithm.exits == plain_algorithm.exits
        for run, weight in ((changed, 0.0), (plain, 0.7)):
            submitted = np.asarray(run.evaluator.submitted[-1].payload.array)
            expected = _expected_positions(
                vehicle,
                w=weight,
                c1=1.5,
                c2=1.5,
                rng_state=run.optimization.root.strategy.algorithm.entries[-1],
            )
            np.testing.assert_allclose(submitted, expected)
    finally:
        changed.close()
        plain.close()


def test_the_particle_columns_migrate_across_replacements() -> None:
    problem = _sphere_problem()
    genome = GA(
        crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        mutation=MutationUniform(prob_var=0.5),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )._for_driver()
    strategy = _strategy(genome)
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        strategy,
        termination=max_gen(4),
        hard_max_fe=25,
    )
    collections = ("population", "archive", "pareto_archive")
    columns = {"velocity", "pbest_x", "pbest_f", "pbest_cv"}

    def declared(runtime: _Runtime) -> dict[str, set[str]]:
        return {
            name: columns & set(getattr(runtime.optimization.published, name).schema)
            for name in collections
        }

    absent = {name: set() for name in collections}
    present = {name: set(columns) for name in collections}

    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert declared(runtime) == absent
        strategy.pending.algorithm = _swarm(problem)
        assert runtime.step() is StepStatus.ADVANCED
        assert declared(runtime) == present
        assert np.all(
            np.isfinite(runtime.optimization.published.population.get_array("pbest_x"))
        )
        strategy.pending.algorithm = genome
        assert runtime.step() is StepStatus.ADVANCED
        assert declared(runtime) == absent
        before = np.asarray(runtime.optimization.published.population.get_array("x"))
        strategy.pending.algorithm = _swarm(problem)
        assert runtime.step() is StepStatus.ADVANCED
        assert declared(runtime) == present
        published = runtime.optimization.published.population
        pbest_x = np.asarray(published.get_array("pbest_x"))
        x_new = np.asarray(published.get_array("x"))
        for row in range(len(published)):
            assert np.array_equal(pbest_x[row], before[row]) or np.array_equal(
                pbest_x[row], x_new[row]
            )
        assert np.all(np.isfinite(published.get_array("pbest_f")))
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            8,
            5,
            3,
            5,
        ]
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert len(evaluator.submitted) == 4
    finally:
        runtime.close()


def test_a_crossover_replaced_mid_run_is_read_at_the_next_ask() -> None:
    problem = _permutation_problem()
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(_genome_algorithm(problem)),
        initializer=GenomeInitializer(8, 8),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(
            ReplaceComponent(
                Position.parse("strategy.algorithm.crossover"),
                _SingleChildCrossover(),
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [8, 3]
        assert (runtime.optimization.gen, runtime.optimization.decision_count) == (1, 1)
        runtime.request(
            ReplaceComponent(
                Position.parse("strategy.algorithm.crossover"),
                _NoChildrenCrossover(),
            )
        )
        with pytest.raises(ValidationError, match="counts must be positive"):
            runtime.step()
        assert len(evaluator.submitted) == 2
    finally:
        runtime.close()


# ------------------------------------------------------------- preparation


def test_a_problem_the_swarm_does_not_drive_is_refused_before_initial_evaluation() -> (
    None
):
    _assert_problem_refused(
        _sphere_problem(n_obj=2),
        _swarm(_sphere_problem()),
        ConfigurationError,
        "one objective",
    )
    _assert_problem_refused(
        _mixed_problem(), _swarm(_sphere_problem()), ConfigurationError, "continuous"
    )
    _assert_problem_refused(
        _categorical_problem(),
        _swarm(_sphere_problem()),
        ConfigurationError,
        "continuous",
    )
    _assert_problem_refused(
        _permutation_problem(),
        _swarm(_sphere_problem()),
        ConfigurationError,
        "BoundsService",
    )


# ------------------------------------------------------- shared position update


def test_velocity_clipping_keeps_the_clipped_value() -> None:
    problem = _sphere_problem()
    evaluator = ScriptedEvaluator()
    swarm = _swarm(problem, cls=_RecordingSwarm, v_max=0.05)
    runtime = _runtime(problem, evaluator, _strategy(swarm))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        start = runtime.optimization.published.population
        assert runtime.step() is StepStatus.ADVANCED
        vehicle = runtime.optimization.published.population
        expected = _expected_velocity(
            start, w=0.7, c1=1.5, c2=1.5, v_max=0.05, rng_state=swarm.entries[0]
        )
        assert swarm.exits[0] != swarm.entries[0]
        np.testing.assert_allclose(np.asarray(vehicle.get_array("velocity")), expected)
        assert np.any(np.isclose(np.abs(expected), 0.05))
        x = np.asarray(start.get_array("x"))
        np.testing.assert_allclose(
            np.asarray(evaluator.submitted[1].payload.array), x + expected
        )
        assert np.all(x + expected >= LOWER)
        assert np.all(x + expected <= UPPER)
    finally:
        runtime.close()


def test_a_constraint_handler_repairs_the_positions_it_evaluates() -> None:
    handler = _ClampHandler()
    problem = _constrained_problem(handler)
    evaluator = ScriptedEvaluator()
    swarm = _swarm(problem, cls=_RecordingSwarm)
    runtime = _runtime(problem, evaluator, _strategy(swarm), hard_max_fe=13)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        start = runtime.optimization.published.population
        assert runtime.step() is StepStatus.ADVANCED
        vehicle = runtime.optimization.published.population
        x = np.asarray(vehicle.get_array("x"))
        expected = _expected_velocity(
            start, w=0.7, c1=1.5, c2=1.5, v_max=None, rng_state=swarm.entries[0]
        )
        moved = np.asarray(start.get_array("x")) + expected > 0.5
        assert np.any(moved)
        assert handler.repairs == 5
        assert np.all(x <= 0.5)
        np.testing.assert_allclose(np.asarray(vehicle.get_array("velocity")), expected)
        assert not np.allclose(
            x[moved] - np.asarray(start.get_array("x"))[moved], expected[moved]
        )
        values = np.asarray(vehicle.get_array("g"))
        sums = np.asarray([float(np.sum(row)) for row in x])
        np.testing.assert_allclose(values[:, 0], sums)
        np.testing.assert_allclose(
            np.asarray(vehicle.get_array("cv")), np.maximum(sums, 0.0)
        )
        np.testing.assert_allclose(
            np.asarray(vehicle.get_array("f"))[:, 0],
            [float(np.sum(row**2)) for row in x],
        )
    finally:
        runtime.close()


def test_the_swarm_tell_refuses_a_short_or_a_repeated_offspring() -> None:
    problem = _sphere_problem()
    component = _swarm(problem)
    x = np.asarray([[0.1, 0.2], [0.3, -0.4], [0.5, 0.6], [-0.7, 0.8], [0.9, -1.0]])
    population = Population(_particle_attributes(problem), len(x), space=problem.space)
    values = {
        "x": x,
        "f": np.asarray([_sphere(row) for row in x]),
        "velocity": np.zeros_like(x),
        "pbest_x": x,
        "pbest_f": np.asarray([_sphere(row) for row in x]),
        "pbest_cv": np.zeros(len(x)),
    }
    population._extend_internal({**values, "id": np.arange(len(x))}, preserve_ids=True)
    for cells, ids in (
        ([0, 1, 2, 3], [8, 9, 10, 11]),
        (list(range(5)), [8, 9, 10, 11, 9]),
        (list(range(5)), [-1, 9, 10, 11, 12]),
    ):
        offspring = population.empty_like(capacity=len(cells))
        offspring._extend_internal(
            {
                **{name: column[cells] for name, column in values.items()},
                "id": np.asarray(ids),
            },
            preserve_ids=True,
            allow_duplicate_ids=True,
        )
        with pytest.raises(ValidationError):
            component.tell(population, offspring, None, comparator=None)
        assert np.asarray(population.get_array("id")).tolist() == [0, 1, 2, 3, 4]


# ------------------------------------------------------- declaring components


def test_each_selection_and_operator_draws_from_the_stream_of_its_own_position() -> (
    None
):
    problem = _tied_problem()

    def run(**changes: int) -> dict[str, Any]:
        seeds = {
            "algorithm": 11,
            "parents": 21,
            "survivors": 31,
            "crossover": 41,
            "mutation": 51,
        }
        seeds.update(changes)
        parent_selection = TournamentSelection(2)
        parent_selection.seed = seeds["parents"]
        survivor_selection = TruncationSelection(randomize_ties=True)
        survivor_selection.seed = seeds["survivors"]
        crossover = _RecordingParentsCrossover()
        crossover.seed = seeds["crossover"]
        mutation = SwapMutation()
        mutation.seed = seeds["mutation"]
        algorithm = GenomeGA(
            crossover, mutation, parent_selection, survivor_selection
        )._for_driver()
        algorithm.seed = seeds["algorithm"]
        evaluator = ScriptedEvaluator()
        runtime = _runtime(
            problem,
            evaluator,
            _strategy(algorithm),
            initializer=GenomeInitializer(8, 5),
        )
        try:
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.ADVANCED
            return {
                "parents": crossover.parents_seen,
                "children": _request_rows(evaluator)[1:],
                "survivors": _ids(runtime.optimization.published.population),
            }
        finally:
            runtime.close()

    base = run()
    assert run(algorithm=12) == base
    parents_reseeded = run(parents=22)
    assert parents_reseeded["parents"] != base["parents"]
    survivors_reseeded = run(survivors=32)
    assert survivors_reseeded["survivors"] != base["survivors"]
    crossover_reseeded = run(crossover=42)
    assert crossover_reseeded["parents"] == base["parents"]
    assert crossover_reseeded["children"] != base["children"]
    mutation_reseeded = run(mutation=52)
    assert mutation_reseeded["parents"] == base["parents"]
    assert mutation_reseeded["children"] != base["children"]


def test_the_genome_methods_win_and_receive_their_own_streams() -> None:
    problem = _permutation_problem()
    crossover, mutation = _SelfRngCrossover(), _SelfRngMutation()
    algorithm = GenomeGA(
        crossover, mutation, SequentialSelection(), TruncationSelection()
    )._for_driver()
    runtime = _runtime(
        problem,
        ScriptedEvaluator(),
        _strategy(algorithm),
        initializer=GenomeInitializer(8, 5),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert crossover.entries == ["crossover_genomes"]
        assert mutation.entries == ["mutate_genomes"]
        assert mutation.spaces == [problem.space]
    finally:
        runtime.close()


def test_operator_genomes_are_checked_before_they_are_evaluated() -> None:
    problem = _sequence_problem()
    algorithm = GenomeGA(
        _LongCrossover(),
        SequenceMutation(alphabet=tuple(range(8)), min_length=2, max_length=6),
        SequentialSelection(),
        TruncationSelection(),
    )._for_driver()
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(algorithm),
        initializer=GenomeInitializer(8, 5),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="invalid genomes"):
            runtime.step()
        assert len(evaluator.submitted) == 1
        assert runtime.ledger.charged == 8
    finally:
        runtime.close()


def test_a_component_that_updates_every_row_needs_one_candidate_per_row() -> None:
    problem = _sphere_problem()
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        _strategy(_OneShort()),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        events = len(runtime.ledger.events)
        with pytest.raises(ValidationError, match="one candidate per row"):
            runtime.step()
        assert len(evaluator.submitted) == 1
        assert len(runtime.ledger.events) == events
        assert runtime.ledger.charged == 8
    finally:
        runtime.close()


def test_the_true_objective_source_reaches_the_population_and_the_archive() -> None:
    for problem, algorithm, initializer in (
        (_sphere_problem(), _swarm(_sphere_problem()), RandomInitializer(8, 5)),
        (
            _permutation_problem(),
            _genome_algorithm(_permutation_problem()),
            GenomeInitializer(8, 5),
        ),
    ):
        runtime = _runtime(
            problem, SerialEvaluator(), _strategy(algorithm), initializer=initializer
        )
        try:
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.ADVANCED
            for collection in (
                runtime.optimization.published.population,
                runtime.optimization.published.archive,
            ):
                np.testing.assert_array_equal(
                    np.asarray(collection.get_array(OBJECTIVE_SOURCE_COLUMN)),
                    np.full(len(collection), OBJECTIVE_SOURCE_CODES[TRUE]),
                )
        finally:
            runtime.close()


# ------------------------------------------------------- replaying the draws


class _RecordingCrossover(OrderCrossover):
    """Record the generator state on both sides of every crossover call."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[Any] = []
        self.exits: list[Any] = []

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        generator = _operator_rng(self, rng)
        self.entries.append(copy.deepcopy(generator.bit_generator.state))
        offspring = super().crossover_batch(parents_batch, bounds, rng)
        self.exits.append(copy.deepcopy(generator.bit_generator.state))
        return offspring


class _RecordingMutation(SwapMutation):
    """Record the generator state on both sides of every mutation call."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[Any] = []
        self.exits: list[Any] = []

    def mutate_batch(self, candidates_batch, mutate_range=None, rng=None):
        generator = _operator_rng(self, rng)
        self.entries.append(copy.deepcopy(generator.bit_generator.state))
        offspring = super().mutate_batch(candidates_batch, mutate_range, rng)
        self.exits.append(copy.deepcopy(generator.bit_generator.state))
        return offspring


class _RecordingPublicSwarm(PSO):
    """Record the generator state on both sides of every ask of the public PSO."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[Any] = []
        self.exits: list[Any] = []

    def ask(self, request, state):
        generator = algorithm_context(state).rng
        self.entries.append(copy.deepcopy(generator.bit_generator.state))
        batch = super().ask(request, state)
        self.exits.append(copy.deepcopy(generator.bit_generator.state))
        return batch


def _submitted(evaluator: Any) -> list[dict[str, Any]]:
    """Return the ids and payload rows of the last submitted request."""
    request = evaluator.submitted[-1]
    return [
        {
            "ids": np.asarray(request.candidate_ids, dtype=np.int64).tolist(),
            "genomes": _genome_rows(request.payload),
        }
    ]


def _genome_record(
    population: Any, archive: Any, requests: list[Any]
) -> dict[str, Any]:
    return {
        "population": _rows(population, "id", "f"),
        "archive": _rows(archive, "id", "f"),
        "population_genomes": _genome_rows(population.genomes),
        "archive_genomes": _genome_rows(archive.genomes),
        "requests": requests,
    }


def _swarm_record(population: Any, archive: Any, requests: list[Any]) -> dict[str, Any]:
    return {
        "population": _rows(
            population,
            "id",
            "x",
            "f",
            "velocity",
            "pbest_x",
            "pbest_f",
            "pbest_cv",
        ),
        "archive": _rows(archive, "x", "f"),
        "requests": requests,
    }


def test_a_replayed_permutation_run_matches_the_public_genome_algorithm() -> None:
    problem = _permutation_problem()
    public_crossover, public_mutation = _RecordingCrossover(), _RecordingMutation()
    public_evaluator = ScriptedEvaluator()
    optimizer = (
        PublicOptimizer(problem)
        .set_initializer(GenomeInitializer(8, 5, seed=5))
        .set_algorithm(
            GenomeGA(
                public_crossover,
                public_mutation,
                SequentialSelection(),
                TruncationSelection(),
            )
        )
        .set_strategy(DirectStrategy(3))
        .set_evaluator(public_evaluator)
        .set_termination(max_gen(2))
    )
    public: list[dict[str, Any]] = []
    iterator = optimizer.iterate()
    for _ in range(3):
        state = next(iterator)
        records = [] if state.step == 0 else _submitted(public_evaluator)
        public.append(_genome_record(state.population, state.archive, records))

    driven_crossover, driven_mutation = _RecordingCrossover(), _RecordingMutation()
    algorithm = GenomeGA(
        driven_crossover,
        driven_mutation,
        SequentialSelection(),
        TruncationSelection(),
    )._for_driver()
    driven_evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        driven_evaluator,
        _strategy(algorithm),
        initializer=GenomeInitializer(8, 5, seed=5),
    )
    try:
        driven: list[dict[str, Any]] = []
        for step in range(3):
            if step:
                _replay(runtime, "crossover", public_crossover.entries[step - 1])
                _replay(runtime, "mutation", public_mutation.entries[step - 1])
            assert runtime.step() is StepStatus.ADVANCED
            records = [] if step == 0 else _submitted(driven_evaluator)
            driven.append(
                _genome_record(
                    runtime.optimization.published.population,
                    runtime.optimization.published.archive,
                    records,
                )
            )
        assert driven_crossover.entries == public_crossover.entries
        assert driven_crossover.exits == public_crossover.exits
        assert driven_mutation.entries == public_mutation.entries
        assert driven_mutation.exits == public_mutation.exits
        assert driven == public
    finally:
        runtime.close()


def _replay(runtime: _Runtime, operator: str, state: Any) -> None:
    """Make the position of one driven operator continue from ``state``."""
    position = Position.parse(f"strategy.algorithm.{operator}")
    runtime.streams.stream(position).bit_generator.state = copy.deepcopy(state)


def test_a_replayed_swarm_run_matches_the_public_particle_swarm() -> None:
    problem = _sphere_problem()
    public_swarm = _RecordingPublicSwarm()
    public_evaluator = ScriptedEvaluator()
    optimizer = (
        PublicOptimizer(problem)
        .set_initializer(RandomInitializer(8, 5, seed=5))
        .set_algorithm(public_swarm)
        .set_strategy(DirectStrategy(5))
        .set_evaluator(public_evaluator)
        .set_termination(max_gen(2))
    )
    public: list[dict[str, Any]] = []
    iterator = optimizer.iterate()
    for _ in range(3):
        state = next(iterator)
        records = [] if state.step == 0 else _submitted(public_evaluator)
        public.append(_swarm_record(state.population, state.archive, records))

    driven_swarm = _swarm(problem, cls=_RecordingSwarm)
    driven_evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        driven_evaluator,
        _strategy(driven_swarm),
        initializer=RandomInitializer(8, 5, seed=5),
    )
    try:
        driven: list[dict[str, Any]] = []
        for step in range(3):
            if step:
                runtime.streams.stream(
                    Position.parse("strategy.algorithm")
                ).bit_generator.state = copy.deepcopy(public_swarm.entries[step - 1])
            assert runtime.step() is StepStatus.ADVANCED
            records = [] if step == 0 else _submitted(driven_evaluator)
            driven.append(
                _swarm_record(
                    runtime.optimization.published.population,
                    runtime.optimization.published.archive,
                    records,
                )
            )
        assert driven_swarm.entries == public_swarm.entries
        assert driven_swarm.exits == public_swarm.exits
        assert driven == public
    finally:
        runtime.close()

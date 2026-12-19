"""The steady-state strategy on a driven, refilling run."""

from __future__ import annotations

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
    TruncationSelection,
)
from saealib._observations import TRUE
from saealib.algorithms.ga import _GAComponent
from saealib.algorithms.genome_ga import GenomeGA, _GenomeGAComponent
from saealib.algorithms.pso import PSO, _PSOComponent
from saealib.component.config import capture_configuration
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driver import _Runtime
from saealib.execution.driving import Optimizer, StepStatus
from saealib.execution.evaluator import EvaluationStatus, SerialEvaluator
from saealib.execution.initializer import GenomeInitializer, RandomInitializer
from saealib.execution.ledger import EvaluationPlan, PlannedEvaluation
from saealib.operators import OrderCrossover, SwapMutation
from saealib.operators.crossover import Crossover
from saealib.operators.mutation import Mutation
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.policies.evaluation import (
    EvaluateAll,
    FidelityPromotion,
    _EvaluationPlannerComponent,
)
from saealib.policies.feedback import (
    OBJECTIVE_SOURCE_CODES,
    NoFeedback,
    TrueOnlyFeedback,
)
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem import Problem
from saealib.space import PermutationSpace
from saealib.strategies.direct import (
    DirectStrategy,
    SteadyStateStrategy,
    _direct_component,
    _DirectStrategyComponent,
)
from saealib.termination import max_fe, max_gen

DIM = 2
LOWER = [-5.0, -5.0]
UPPER = [5.0, 5.0]

_GA_FIELDS = (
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

# ------------------------------------------------------------------ problems


def _sphere(x: Any) -> np.ndarray:
    return np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))])


def _sphere_problem() -> Problem:
    return Problem(
        func=_sphere,
        dim=DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=LOWER,
        ub=UPPER,
    )


def _tour(values: Any) -> np.ndarray:
    return np.asarray([sum((index + 1) * value for index, value in enumerate(values))])


def _permutation_problem() -> Problem:
    space = PermutationSpace(6)
    return Problem(
        func=_tour, dim=space.dim, n_obj=1, direction=np.array([-1.0]), space=space
    )


# ---------------------------------------------------------------- components


def _ga(*, crossover: Any = None, mutation: Any = None) -> GA:
    return GA(
        crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4)
        if crossover is None
        else crossover,
        mutation=MutationUniform(prob_var=0.5) if mutation is None else mutation,
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _recording_ga(
    problem: Problem, *, fail_ask_at: Any = (), fail_tell_at: Any = ()
) -> _RecordingGA:
    """Return a recording driven algorithm of the standard settings."""
    settings = _ga()._for_driver()
    return _RecordingGA(
        **{name: getattr(settings, name) for name in _GA_FIELDS},
        fail_ask_at=fail_ask_at,
        fail_tell_at=fail_tell_at,
    )


class _RecordingGA(_GAComponent):
    """Record the asks and tells of a driven algorithm and fail on request.

    Both records are lists and a failure is queued by the ordinal of the call:
    a run journals attribute writes, so a counter would be rolled back with the
    failed trial the test counts.
    """

    def __init__(
        self, *, fail_ask_at: Any = (), fail_tell_at: Any = (), **options: Any
    ) -> None:
        super().__init__(**options)
        self.fail_ask_at = list(fail_ask_at)
        self.fail_tell_at = list(fail_tell_at)
        self.asks: list[int] = []
        self.probs: list[float] = []
        self.tells: list[list[int]] = []

    def ask(self, population, archive, *, n_offspring, comparator):
        self.asks.append(int(n_offspring))
        self.probs.append(float(self.crossover.prob))
        candidates = super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )
        if self.fail_ask_at and self.fail_ask_at[0] == len(self.asks):
            self.fail_ask_at.pop(0)
            raise RuntimeError("the generation refused")
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        super().tell(population, offspring, feedback, comparator=comparator)
        self.tells.append(_ids(offspring))
        if self.fail_tell_at and self.fail_tell_at[0] == len(self.tells):
            self.fail_tell_at.pop(0)
            raise RuntimeError("the feedback was refused")


class _WholePopulationGA(_GAComponent):
    """Declare that one proposal updates every row of the working population."""

    _requires_full_population = True


class _RefillingDirect(DirectStrategy):
    """Declare refill on a strategy that proposes its own offspring count."""

    supports_async_refill = True


class _CountingSwarm(_PSOComponent):
    """Record the asks of a driven swarm."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.asks: list[int] = []

    def ask(self, population, archive, *, n_offspring, comparator):
        self.asks.append(1)
        return super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )


def _swarm(problem: Problem) -> _CountingSwarm:
    component = PSO()._for_driver()
    return _CountingSwarm(
        w=component.w,
        c1=component.c1,
        c2=component.c2,
        v_max=component.v_max,
    )


def _genome_component(problem: Problem) -> _GenomeGAComponent:
    return GenomeGA(
        OrderCrossover(), SwapMutation(), SequentialSelection(), TruncationSelection()
    )._for_driver()


class _MeanCrossover(Crossover):
    """Cross each parent group into the mean of its parents without drawing."""

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del bounds, rng
        mean = parents_batch.mean(axis=1, keepdims=True)
        return np.repeat(mean, self.n_children, axis=1)


class _ShiftMutation(Mutation):
    """Shift every candidate by a fixed offset without drawing."""

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del mutate_range, rng
        return candidates_batch + 0.25


class _PromotionHolder(_EvaluationPlannerComponent):
    """Hold the promotion planner a test hands it and plan nothing."""

    def __init__(self, planner: Any) -> None:
        self.planner = planner

    def plan(self, candidates, acquisition):
        del candidates, acquisition
        return EvaluationPlan()


class _ContractPlanner(_EvaluationPlannerComponent):
    """Return the plan a test builds from the candidate ids."""

    def __init__(self, build: Any) -> None:
        self.build = build

    def plan(self, candidates, acquisition):
        del acquisition
        return self.build(np.asarray(candidates.get_array("id"), dtype=np.int64))


class _UnknownCandidateFeedback(TrueOnlyFeedback):
    """Name a candidate the delivery did not evaluate in every feedback."""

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
        candidates_named = np.array(result.candidate_ids, dtype=np.int64, copy=True)
        candidates_named[-1] = 999
        return replace(result, candidate_ids=candidates_named)


class _HeldEvaluator(ScriptedEvaluator):
    """Delay every request and hold the ones a test keeps from arriving."""

    def __init__(self, *, delay: int = 0) -> None:
        super().__init__()
        self.delay = delay
        self.hold_new = False
        self.held: list[int] = []
        self.active = 0
        self.max_active = 0
        self.closed: set[int] = set()

    def submit(self, request, problem):
        handle = super().submit(request, problem)
        request_id = int(request.request_id)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.delays[request_id] = 100_000 if self.hold_new else self.delay
        if self.hold_new:
            self.held.append(request_id)
        return handle

    def release(self, request_id: int) -> None:
        """Let a held request complete on the next poll."""
        self.delays[request_id] = 0

    def collect(self, handle, *, wait=True):
        updates = super().collect(handle, wait=wait)
        for update in updates:
            request_id = int(update.request_id)
            if (
                update.status in (EvaluationStatus.COMPLETED, EvaluationStatus.FAILED)
                and request_id not in self.closed
            ):
                self.closed.add(request_id)
                self.active -= 1
        return updates


# ------------------------------------------------------------------- helpers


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
    return _runtime_configured(root, problem, evaluator, seed=7, **options)


def _settle(runtime: _Runtime) -> StepStatus:
    """Step until the run leaves the waiting state."""
    for _ in range(20):
        status = runtime.step()
        if status is not StepStatus.WAITING:
            return status
    raise AssertionError("the trial stayed open")


def _drive(runtime: _Runtime) -> list[StepStatus]:
    """Step the run to its end and return the statuses it published."""
    statuses: list[StepStatus] = []
    for _ in range(40):
        status = runtime.step()
        statuses.append(status)
        if status is StepStatus.FINISHED:
            return statuses
    raise AssertionError("the run stayed open")


def _ids(collection: Any) -> list[int]:
    return np.asarray(collection.get_array("id"), dtype=np.int64).tolist()


def _rows(collection: Any, *names: str) -> dict[str, Any]:
    return {
        name: np.asarray(collection.get_array(name)).round(12).tolist()
        for name in names
    }


def _assert_true_values(state: Any) -> None:
    """Check every published row against the true value of its genome."""
    seen: dict[int, tuple[list[float], float]] = {}
    for collection in (state.population, state.archive, state.pareto_archive):
        candidates = _ids(collection)
        assert len(set(candidates)) == len(candidates)
        genomes = np.asarray(collection.get_array("x"), dtype=float)
        values = np.asarray(collection.get_array("f"), dtype=float)[:, 0]
        np.testing.assert_allclose(values, [_sphere(row)[0] for row in genomes])
        np.testing.assert_array_equal(
            np.asarray(collection.get_array(OBJECTIVE_SOURCE_COLUMN)),
            np.full(len(collection), OBJECTIVE_SOURCE_CODES[TRUE]),
        )
        for candidate_id, genome, value in zip(
            candidates, genomes.tolist(), values.tolist()
        ):
            row = (np.round(genome, 12).tolist(), round(value, 12))
            assert seen.setdefault(candidate_id, row) == row


def _state_record(state: Any) -> dict[str, Any]:
    return {
        "step": state.step,
        "fe": state.fe,
        "gen": state.gen,
        "decision_count": state.decision_count,
        "population": _rows(state.population, "id", "x", "f", "g", "cv"),
        "archive": _rows(state.archive, "id", "x", "f", "g", "cv"),
    }


def _replay_initializer(runtime: _Runtime, seed: int) -> None:
    """Give the driven initializer the stream the template run drew from."""
    state = np.random.default_rng(seed).bit_generator.state
    runtime.streams.stream(Position.parse("initializer")).bit_generator.state = state


def _template_states(problem: Problem) -> list[dict[str, Any]]:
    """Return what each generation of the template steady-state run published."""
    optimizer = (
        PublicOptimizer(problem)
        .set_initializer(RandomInitializer(8, 5, seed=5))
        .set_algorithm(_ga(crossover=_MeanCrossover(), mutation=_ShiftMutation()))
        .set_strategy(SteadyStateStrategy())
        .set_evaluator(SerialEvaluator())
        .set_termination(max_gen(4))
    )
    return [_state_record(state) for state in optimizer.iterate()]


# --------------------------------------------------------- driven refill runs


def test_a_steady_state_refill_tells_each_candidate_on_arrival() -> None:
    problem = _sphere_problem()
    evaluator = _HeldEvaluator()
    algorithm = _recording_ga(problem)
    runtime = _runtime(
        problem,
        evaluator,
        SteadyStateStrategy()._for_driver(algorithm=algorithm),
        termination=max_gen(5),
        max_pending=3,
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert (
            runtime.optimization.gen,
            runtime.optimization.decision_count,
            runtime.ledger.charged,
        ) == (
            0,
            0,
            8,
        )
        assert algorithm.asks == []
        assert algorithm.tells == []
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            3,
            3,
            2,
        ]
        evaluator.hold_new = True
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
        assert evaluator.max_active == 3
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            3,
            3,
            2,
            1,
            1,
            1,
        ]
        assert runtime.ledger.charged == 11
        evaluator.release(evaluator.held[2])
        assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.tells == [[10]]
        evaluator.release(evaluator.held[1])
        assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.tells == [[10], [9]]
        evaluator.release(evaluator.held[0])
        assert runtime.step() is StepStatus.WAITING
        assert algorithm.tells == [[10], [9], [8]]
        evaluator.hold_new = False
        evaluator.release(evaluator.held[3])
        assert runtime.step() is StepStatus.WAITING
        evaluator.release(evaluator.held[4])
        assert runtime.step() is StepStatus.FINISHED
        assert algorithm.tells == [[10], [9], [8], [11], [12]]
        assert runtime.ledger.outstanding() == 0
        assert (
            runtime.optimization.gen,
            runtime.optimization.decision_count,
            runtime.ledger.charged,
        ) == (
            5,
            5,
            13,
        )
        assert runtime.optimization.finish_reason == "termination"
        assert len(runtime.optimization.observation.archive) == 13
        assert len(runtime.optimization.observation.population) == 5
        _assert_true_values(runtime.optimization.observation)
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("termination", "options", "expected", "holds"),
    [
        (
            max_gen(5),
            {"hard_max_fe": 11},
            (3, 3, 11, "hard_max_fe", [[8], [9], [10]]),
            True,
        ),
        (
            max_fe(13),
            {},
            (5, 5, 13, "termination", [[8], [9], [10], [11], [12]]),
            False,
        ),
    ],
    ids=["hard_max_fe", "max_fe"],
)
def test_a_stop_cause_drains_the_open_plans(
    termination: Any,
    options: dict[str, Any],
    expected: tuple[Any, ...],
    holds: bool,
) -> None:
    problem = _sphere_problem()
    evaluator = _HeldEvaluator(delay=2)
    algorithm = _recording_ga(problem)
    runtime = _runtime(
        problem,
        evaluator,
        SteadyStateStrategy()._for_driver(algorithm=algorithm),
        termination=termination,
        max_pending=4,
        **options,
    )
    gen, decision_count, charged, reason, tells = expected
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.refill is True
        evaluator.max_active = 0
        if holds:
            evaluator.hold_new = True
            for _ in range(3):
                assert runtime.step() is StepStatus.ADVANCED
            assert runtime.ledger.outstanding() == 3
            assert runtime.step() is StepStatus.WAITING
            assert runtime.ledger.outstanding() == 3
            assert runtime.optimization.finish_reason is None
            evaluator.hold_new = False
            for request_id in evaluator.held:
                evaluator.release(request_id)
        assert _drive(runtime)[-1] is StepStatus.FINISHED
        assert evaluator.max_active >= 2
        assert (
            runtime.optimization.gen,
            runtime.optimization.decision_count,
            runtime.ledger.charged,
        ) == (
            gen,
            decision_count,
            charged,
        )
        assert runtime.optimization.finish_reason == reason
        assert runtime.ledger.outstanding() == 0
        assert algorithm.tells == tells
        _assert_true_values(runtime.optimization.observation)
    finally:
        runtime.close()


def test_a_driven_genome_ga_run_on_a_permutation_space_refills_and_drains() -> None:
    problem = _permutation_problem()
    evaluator = _HeldEvaluator(delay=2)
    runtime = _runtime(
        problem,
        evaluator,
        SteadyStateStrategy()._for_driver(
            algorithm=_genome_component(_permutation_problem())
        ),
        initializer=GenomeInitializer(8, 5),
        termination=max_gen(4),
        max_pending=3,
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.refill is True
        evaluator.max_active = 0
        assert _drive(runtime)[-1] is StepStatus.FINISHED
        assert evaluator.max_active >= 2
        assert (
            runtime.optimization.gen,
            runtime.optimization.decision_count,
            runtime.ledger.charged,
        ) == (
            4,
            4,
            12,
        )
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.ledger.outstanding() == 0
        assert len(runtime.optimization.published.archive) == 12
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert problem.space.validate(collection.genomes).valid
            genomes = collection.genomes.array
            np.testing.assert_array_equal(
                np.asarray(collection.get_array("f"), dtype=float)[:, 0],
                [_tour(row)[0] for row in np.asarray(genomes)],
            )
    finally:
        runtime.close()


@pytest.mark.parametrize("max_pending", [None, 1])
def test_a_driven_steady_state_reaches_the_state_the_template_strategy_reaches(
    max_pending: int | None,
) -> None:
    """Replay the template trajectory on the same input.

    Step 0 draws the same rows from the same stream and the operators draw
    nothing, so both runs see the same candidates.  A refilling run publishes
    the candidate it issued before its result arrives, so with ``max_pending=1``
    the published population trails the template run by one step while the final
    state is identical; ``max_pending >= 2`` keeps several candidates in flight
    and is a different trajectory by design.
    """
    problem = _sphere_problem()
    reference = _template_states(problem)
    evaluator = SerialEvaluator() if max_pending is None else _HeldEvaluator(delay=1)
    runtime = _runtime(
        problem,
        evaluator,
        SteadyStateStrategy()._for_driver(
            algorithm=_ga(
                crossover=_MeanCrossover(), mutation=_ShiftMutation()
            )._for_driver()
        ),
        termination=max_gen(4),
        max_pending=max_pending,
    )
    try:
        _replay_initializer(runtime, 5)
        assert _settle(runtime) is StepStatus.ADVANCED
        driven = [_state_record(runtime.optimization.observation)]
        while True:
            status = runtime.step()
            if status is StepStatus.FINISHED:
                break
            if status is StepStatus.ADVANCED:
                driven.append(_state_record(runtime.optimization.observation))
        assert _state_record(runtime.optimization.observation) == reference[-1]
        if max_pending is None:
            assert driven == reference
        else:
            assert [len(record["archive"]["id"]) for record in driven] == [
                8,
                8,
                9,
                10,
                11,
            ]
    finally:
        runtime.close()


def test_the_steady_state_strategy_forces_one_candidate_and_refill() -> None:
    mutated = SteadyStateStrategy()
    mutated.n_offspring = 4
    mutated.supports_async_refill = False
    problem = _sphere_problem()
    evaluator = _HeldEvaluator()
    algorithm = _recording_ga(problem)
    root = Optimizer(
        strategy=mutated._for_driver(algorithm=algorithm),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
    )
    entry = capture_configuration(build_tree(root))[Position.parse("strategy")]
    assert dict(entry.parameters)["n_offspring"] == 1
    assert dict(entry.parameters)["supports_async_refill"] is True
    runtime = _runtime_configured(root, problem, evaluator, seed=7, max_pending=2)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        evaluator.hold_new = True
        for _ in range(2):
            assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.asks == [1, 1]
        assert evaluator.max_active == 2
        assert runtime.ledger.outstanding() == 2
    finally:
        runtime.close()


def test_a_direct_subclass_that_declares_refill_refills() -> None:
    problem = _sphere_problem()
    evaluator = _HeldEvaluator(delay=1)
    algorithm = _recording_ga(problem)
    component = _RefillingDirect(2)._for_driver(algorithm=algorithm)
    assert component.supports_async_refill is True
    runtime = _runtime_configured(
        Optimizer(
            strategy=component,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(3),
        ),
        problem,
        evaluator,
        seed=7,
        max_pending=4,
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        evaluator.max_active = 0
        evaluator.hold_new = True
        for _ in range(2):
            assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.refill is True
        assert runtime.ledger.outstanding() == 4
        assert evaluator.max_active == 4
        assert algorithm.asks == [2, 2]
        evaluator.hold_new = False
        for request_id in evaluator.held:
            evaluator.release(request_id)
        assert _drive(runtime)[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_the_direct_strategy_forwards_its_offspring_count() -> None:
    for n_offspring in (2, 1):
        evaluator = _HeldEvaluator(delay=1)
        algorithm = _recording_ga(_sphere_problem())
        root = Optimizer(
            strategy=DirectStrategy(n_offspring)._for_driver(algorithm=algorithm),
            initializer=RandomInitializer(8, 5),
            termination=max_gen(2),
        )
        parameters = dict(
            capture_configuration(build_tree(root))[
                Position.parse("strategy")
            ].parameters
        )
        assert parameters["n_offspring"] == n_offspring
        assert parameters["supports_async_refill"] is False
        runtime = _runtime_configured(
            root, _sphere_problem(), evaluator, seed=7, max_pending=2
        )
        try:
            assert _settle(runtime) is StepStatus.ADVANCED
            charged = runtime.ledger.charged
            advanced = 0
            while advanced < 2:
                if runtime.step() is StepStatus.ADVANCED:
                    assert runtime.ledger.charged - charged == n_offspring
                    charged = runtime.ledger.charged
                    assert runtime.ledger.outstanding() == 0
                    advanced += 1
            assert algorithm.asks == [n_offspring, n_offspring]
            assert runtime.optimization.refill is False
        finally:
            runtime.close()


# --------------------------------------------------------- algorithm refusals


def test_a_full_population_algorithm_is_refused_with_async_refill() -> None:
    with pytest.raises(ConfigurationError, match="updates every row"):
        SteadyStateStrategy()._for_driver(algorithm=PSO()._for_driver())
    with pytest.raises(ConfigurationError, match="updates every row"):
        _direct_component(
            n_offspring=1,
            algorithm=PSO()._for_driver(),
            supports_async_refill=True,
        )
    whole = _WholePopulationGA(
        **{name: getattr(_ga()._for_driver(), name) for name in _GA_FIELDS}
    )
    with pytest.raises(ConfigurationError, match="updates every row"):
        _direct_component(n_offspring=1, algorithm=whole, supports_async_refill=True)
    with pytest.raises(ConfigurationError, match="updates every row"):
        _DirectStrategyComponent(
            n_offspring=1,
            algorithm=whole,
            evaluation_planner=EvaluateAll()._for_driver(),
            feedback_builder=TrueOnlyFeedback(),
            supports_async_refill=True,
        )
    assert (
        _direct_component(n_offspring=1, algorithm=whole).supports_async_refill is False
    )
    runtime = _runtime(
        _sphere_problem(),
        SerialEvaluator(),
        DirectStrategy(1)._for_driver(algorithm=PSO()._for_driver()),
    )
    try:
        assert _drive(runtime)[-1] is StepStatus.FINISHED
        assert (runtime.optimization.gen, runtime.ledger.charged) == (2, 18)
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_full_population_replacement_is_rejected_at_the_commit_point() -> None:
    problem = _sphere_problem()
    algorithm = _recording_ga(problem)
    swarm = _swarm(_sphere_problem())
    runtime = _runtime(
        problem,
        SerialEvaluator(),
        SteadyStateStrategy()._for_driver(algorithm=algorithm),
        termination=max_gen(3),
        max_pending=None,
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(ReplaceComponent(Position.parse("strategy.algorithm"), swarm))
        assert len(algorithm.asks) == 1
        assert _check_rejected(runtime, StepStatus.ADVANCED) == "updates every row"
        assert runtime.optimization.root.strategy.algorithm is algorithm
        assert swarm.asks == []
        assert len(algorithm.asks) == 2
    finally:
        runtime.close()


def test_a_rejected_full_population_replacement_keeps_the_published_algorithm() -> None:
    problem = _sphere_problem()
    algorithm = _recording_ga(problem)
    runtime = _runtime(
        problem,
        ScriptedEvaluator(),
        SteadyStateStrategy()._for_driver(algorithm=algorithm),
        termination=max_gen(4),
        max_pending=2,
    )
    swarm = _swarm(_sphere_problem())
    recovery = _recording_ga(_sphere_problem())
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        version = runtime.configuration_version
        runtime.request(ReplaceComponent(Position.parse("strategy.algorithm"), swarm))
        assert _check_rejected(runtime, StepStatus.ADVANCED) == "updates every row"
        assert runtime.optimization.root.strategy.algorithm is algorithm
        assert runtime.configuration_version == version
        runtime.request(
            ReplaceComponent(Position.parse("strategy.algorithm"), recovery)
        )
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.root.strategy.algorithm is recovery
        assert runtime.configuration_version == version + 1
        assert swarm.asks == []
        assert recovery.asks == [1]
    finally:
        runtime.close()


def _check_rejected(runtime: Any, expected: StepStatus) -> str:
    with pytest.warns(RuntimeWarning, match="refused a change"):
        assert runtime.step() is expected
    return "updates every row"


# ------------------------------------------------------------ refused modes


def test_a_full_population_replacement_is_refused_before_an_empty_proposal() -> None:
    """The refusal outranks the empty proposal of a short remaining budget."""
    problem = _sphere_problem()
    runtime = _runtime(
        problem,
        ScriptedEvaluator(),
        SteadyStateStrategy()._for_driver(algorithm=_recording_ga(problem)),
        termination=max_gen(4),
        max_pending=2,
        hard_max_fe=10,
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert len(runtime.optimization.published.population) == 5
        assert runtime.ledger.charged == 8
        swarm = _swarm(_sphere_problem())
        runtime.request(ReplaceComponent(Position.parse("strategy.algorithm"), swarm))
        with pytest.warns(RuntimeWarning, match="refused a change"):
            runtime.step()
        assert runtime.optimization.root.strategy.algorithm is not swarm
        assert runtime.optimization.finish_reason is None
    finally:
        runtime.close()


def test_a_full_population_replacement_is_refused_with_an_empty_population() -> None:
    """The refusal precedes the empty proposal an empty population returns."""
    problem = _sphere_problem()
    runtime = _runtime(
        problem,
        ScriptedEvaluator(),
        SteadyStateStrategy()._for_driver(algorithm=_recording_ga(problem)),
        initializer=RandomInitializer(8, 0),
        termination=max_gen(4),
        max_pending=2,
    )
    swarm = _swarm(_sphere_problem())
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert len(runtime.optimization.published.population) == 0
        assert len(runtime.optimization.published.archive) == 8
        runtime.request(ReplaceComponent(Position.parse("strategy.algorithm"), swarm))
        with pytest.warns(RuntimeWarning, match="refused a change"):
            runtime.step()
        assert runtime.optimization.root.strategy.algorithm is not swarm
        assert runtime.optimization.finish_reason == "empty_proposal"
    finally:
        runtime.close()


def _steady_component() -> Any:
    """Return the steady-state component over a recording algorithm."""
    return SteadyStateStrategy()._for_driver(algorithm=_recording_ga(_sphere_problem()))


def _partial_delivery_steady() -> Any:
    """Return the steady-state component that declares partial delivery."""
    component = _steady_component()
    component.completion = "partial_allowed"
    return component


def _promotion_steady(next_fidelity: int | None = 1) -> Any:
    """Return the steady-state component that holds a promotion planner."""
    return SteadyStateStrategy()._for_driver(
        algorithm=_recording_ga(_sphere_problem()),
        evaluation_planner=_PromotionHolder(
            FidelityPromotion(next_fidelity=next_fidelity)
        ),
    )


@pytest.mark.parametrize(
    ("build", "options", "match", "accepted", "accepted_options", "finishes"),
    [
        (
            _partial_delivery_steady,
            {"max_pending": 2},
            "partial_allowed",
            _steady_component,
            {"max_pending": 2},
            False,
        ),
        (
            _steady_component,
            {"max_pending": 2, "failed_trial_results": "budget"},
            "budget",
            _steady_component,
            {"max_pending": None, "failed_trial_results": "budget"},
            True,
        ),
        (
            _promotion_steady,
            {"max_pending": 2},
            "fidelity_promotion",
            lambda: _promotion_steady(next_fidelity=None),
            {"max_pending": 2},
            False,
        ),
    ],
    ids=["partial-delivery", "budget-result", "promotion-planner"],
)
def test_a_refilling_root_refuses_a_combination_it_cannot_hold(
    build: Any,
    options: dict[str, Any],
    match: str,
    accepted: Any,
    accepted_options: dict[str, Any],
    finishes: bool,
) -> None:
    with pytest.raises(ConfigurationError, match=match):
        _runtime_configured(
            Optimizer(
                strategy=build(),
                initializer=RandomInitializer(8, 5),
                termination=max_gen(2),
            ),
            _sphere_problem(),
            SerialEvaluator(),
            **options,
        )
    runtime = _runtime_configured(
        Optimizer(
            strategy=accepted(),
            initializer=RandomInitializer(8, 5),
            termination=max_gen(2),
        ),
        _sphere_problem(),
        SerialEvaluator(),
        **accepted_options,
    )
    try:
        assert runtime.optimization.refill is True
        if finishes:
            assert runtime.optimization._refilling_run is False
            assert _drive(runtime)[-1] is StepStatus.FINISHED
            assert (runtime.optimization.gen, runtime.ledger.charged) == (2, 10)
            assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_promotion_plan_returned_by_a_planner_is_refused_before_issuing() -> None:
    problem = _sphere_problem()
    planner = _ContractPlanner(
        lambda ids: EvaluationPlan(
            requests=(
                PlannedEvaluation(
                    candidate_ids=ids, fidelity=0, metadata={"next_fidelity": 1}
                ),
            ),
            completion_rule="fidelity_promotion",
        )
    )
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        problem,
        evaluator,
        SteadyStateStrategy()._for_driver(
            algorithm=_recording_ga(problem), evaluation_planner=planner
        ),
        max_pending=2,
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.ledger.charged == 8
        submitted = len(evaluator.submitted)
        with pytest.raises(ConfigurationError, match="fidelity_promotion"):
            runtime.step()
        assert runtime.ledger.charged == 8
        assert len(evaluator.submitted) == submitted
    finally:
        runtime.close()


# ------------------------------------------------------ retries and delivery


def _held_pair(
    failure: dict[str, Any],
) -> tuple[tuple[Any, _HeldEvaluator, _Runtime], tuple[Any, _HeldEvaluator, _Runtime]]:
    """Return a failing and a reference refill run, each with two plans in flight."""
    failing = _recording_ga(_sphere_problem(), **failure)
    failing_evaluator = _HeldEvaluator()
    failing_runtime = _runtime(
        _sphere_problem(),
        failing_evaluator,
        SteadyStateStrategy()._for_driver(algorithm=failing),
        termination=max_gen(3),
        max_pending=3,
    )
    reference = _recording_ga(_sphere_problem())
    reference_evaluator = _HeldEvaluator()
    reference_runtime = _runtime(
        _sphere_problem(),
        reference_evaluator,
        SteadyStateStrategy()._for_driver(algorithm=reference),
        termination=max_gen(3),
        max_pending=3,
    )
    for runtime in (failing_runtime, reference_runtime):
        assert _settle(runtime) is StepStatus.ADVANCED
    for evaluator in (failing_evaluator, reference_evaluator):
        evaluator.hold_new = True
    for _ in range(2):
        assert failing_runtime.step() is StepStatus.ADVANCED
        assert reference_runtime.step() is StepStatus.ADVANCED
    assert failing_runtime.ledger.outstanding() == 2
    return (
        (failing, failing_evaluator, failing_runtime),
        (reference, reference_evaluator, reference_runtime),
    )


def _assert_retried_identically(
    failing_pair: tuple[Any, _HeldEvaluator, _Runtime],
    reference_pair: tuple[Any, _HeldEvaluator, _Runtime],
) -> None:
    """Release the remaining holds and assert both runs end in the same state."""
    _, failing_evaluator, failing_runtime = failing_pair
    _, reference_evaluator, reference_runtime = reference_pair
    for evaluator in (failing_evaluator, reference_evaluator):
        evaluator.hold_new = False
        for request_id in evaluator.held:
            evaluator.release(request_id)
    assert _drive(failing_runtime)[-1] is StepStatus.FINISHED
    assert _drive(reference_runtime)[-1] is StepStatus.FINISHED
    for name in ("population", "archive"):
        assert _rows(
            getattr(failing_runtime.optimization.observation, name), "id", "x", "f"
        ) == _rows(
            getattr(reference_runtime.optimization.observation, name), "id", "x", "f"
        )
    assert failing_runtime.ledger.charged == reference_runtime.ledger.charged
    assert [int(request.request_id) for request in failing_evaluator.submitted] == [
        int(request.request_id) for request in reference_evaluator.submitted
    ]


def test_an_ask_failure_with_plans_in_flight_rolls_back_and_retries() -> None:
    failing_pair, reference_pair = _held_pair({"fail_ask_at": [3]})
    algorithm, evaluator, runtime = failing_pair
    _, _, reference_runtime = reference_pair
    try:
        population = _rows(runtime.optimization.observation.population, "id", "f")
        charged = runtime.ledger.charged
        submitted = len(evaluator.submitted)
        with pytest.raises(RuntimeError, match="the generation refused"):
            runtime.step()
        assert algorithm.asks == [1, 1, 1]
        assert (
            _rows(runtime.optimization.observation.population, "id", "f") == population
        )
        assert runtime.ledger.charged == charged
        assert len(evaluator.submitted) == submitted
        assert runtime.step() is StepStatus.ADVANCED
        assert reference_runtime.step() is StepStatus.ADVANCED
        assert algorithm.asks == [1, 1, 1, 1]
        _assert_retried_identically(failing_pair, reference_pair)
    finally:
        runtime.close()
        reference_runtime.close()


def test_a_tell_failure_in_a_trial_that_delivered_two_plans_is_retried_unchanged() -> (
    None
):
    failing_pair, reference_pair = _held_pair({"fail_tell_at": [2]})
    algorithm, evaluator, runtime = failing_pair
    reference, reference_evaluator, reference_runtime = reference_pair
    try:
        for pair_evaluator in (evaluator, reference_evaluator):
            pair_evaluator.release(pair_evaluator.held[0])
            pair_evaluator.release(pair_evaluator.held[1])
        charged = runtime.ledger.charged
        submitted = len(evaluator.submitted)
        with pytest.raises(RuntimeError, match="the feedback was refused"):
            runtime.step()
        assert algorithm.tells == [[8], [9]]
        assert runtime.ledger.charged == charged
        assert len(evaluator.submitted) == submitted
        assert runtime.ledger.outstanding() == 0
        assert reference_runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.tells == [[8], [9], [8], [9]]
        assert reference.tells == [[8], [9]]
        _assert_retried_identically(failing_pair, reference_pair)
    finally:
        runtime.close()
        reference_runtime.close()


def test_a_failed_request_releases_its_slot_without_a_tell_or_an_archive_row() -> None:
    problem = _sphere_problem()
    evaluator = _HeldEvaluator(delay=1)
    algorithm = _recording_ga(problem)
    runtime = _runtime(
        problem,
        evaluator,
        SteadyStateStrategy()._for_driver(algorithm=algorithm),
        termination=max_gen(3),
        max_pending=2,
        on_failure="skip",
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.script[int(evaluator.submitted[-1].request_id)] = [("fail", 0)]
        assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.tells == []
        assert 8 not in _ids(runtime.optimization.observation.archive)
        assert runtime.ledger.charged == 10
        assert algorithm.asks == [1, 1]
        assert _drive(runtime)[-1] is StepStatus.FINISHED
        assert algorithm.tells == [[9], [10]]
        assert 8 not in _ids(runtime.optimization.observation.archive)
        assert runtime.ledger.outstanding() == 0
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_builder_without_feedback_and_a_builder_naming_an_unevaluated_candidate() -> (
    None
):
    algorithm = _recording_ga(_sphere_problem())
    silent = _runtime(
        _sphere_problem(),
        SerialEvaluator(),
        SteadyStateStrategy()._for_driver(
            algorithm=algorithm, feedback_builder=NoFeedback()
        ),
        max_pending=2,
    )
    try:
        assert _drive(silent)[-1] is StepStatus.FINISHED
        assert algorithm.tells == []
        assert silent.optimization.gen == 2
        assert silent.ledger.charged == 10
        assert 8 in _ids(silent.optimization.observation.archive)
    finally:
        silent.close()
    refusing = _recording_ga(_sphere_problem())
    evaluator = ScriptedEvaluator()
    runtime = _runtime(
        _sphere_problem(),
        evaluator,
        SteadyStateStrategy()._for_driver(
            algorithm=refusing, feedback_builder=_UnknownCandidateFeedback()
        ),
        max_pending=2,
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        charged = runtime.ledger.charged
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="the delivery did not evaluate"):
            runtime.step()
        assert runtime.ledger.charged == charged
        assert len(evaluator.submitted) == submitted
        assert refusing.tells == []
    finally:
        runtime.close()


# ------------------------------------------------------------- replacements


def test_replacing_the_strategy_drains_the_open_plans_before_switching() -> None:
    problem = _sphere_problem()
    evaluator = _HeldEvaluator()
    first = _recording_ga(problem)
    runtime = _runtime(
        problem,
        evaluator,
        SteadyStateStrategy()._for_driver(algorithm=first),
        termination=max_gen(4),
        max_pending=3,
    )
    second = _recording_ga(_sphere_problem())
    replacement = DirectStrategy(2)._for_driver(algorithm=second)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        evaluator.hold_new = True
        for _ in range(2):
            assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.outstanding() == 2
        runtime.request(ReplaceComponent(Position.parse("strategy"), replacement))
        evaluator.hold_new = False
        evaluator.release(evaluator.held[0])
        evaluator.release(evaluator.held[1])
        assert runtime.step() is StepStatus.WAITING
        assert first.tells == [[8], [9]]
        assert second.asks == []
        assert runtime.ledger.outstanding() == 0
        assert runtime.configuration_version == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.refill is False
        assert second.asks == [2]
        assert runtime.configuration_version == 1
        assert _drive(runtime)[-1] is StepStatus.FINISHED
        assert (runtime.optimization.gen, runtime.ledger.charged) == (4, 14)
        assert second.tells == [[10, 11], [12, 13]]
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_replacing_the_algorithm_drains_the_open_plans_before_switching() -> None:
    problem = _sphere_problem()
    evaluator = _HeldEvaluator()
    first = _recording_ga(problem)
    runtime = _runtime(
        problem,
        evaluator,
        SteadyStateStrategy()._for_driver(algorithm=first),
        termination=max_gen(4),
        max_pending=3,
    )
    second = _recording_ga(_sphere_problem())
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        evaluator.hold_new = True
        for _ in range(2):
            assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.outstanding() == 2
        runtime.request(ReplaceComponent(Position.parse("strategy.algorithm"), second))
        assert runtime.step() is StepStatus.WAITING
        assert first.asks == [1, 1]
        assert second.asks == []
        assert runtime.ledger.outstanding() == 2
        assert runtime.configuration_version == 0
        evaluator.release(evaluator.held[0])
        assert runtime.step() is StepStatus.WAITING
        assert runtime.ledger.outstanding() == 1
        assert first.tells == [[8]]
        evaluator.release(evaluator.held[1])
        assert runtime.step() is StepStatus.WAITING
        assert runtime.ledger.outstanding() == 0
        assert first.tells == [[8], [9]]
        assert runtime.configuration_version == 0
        evaluator.hold_new = False
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.configuration_version == 1
        assert runtime.optimization.refill is True
        assert second.asks == [1]
        assert _drive(runtime)[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_full_population_switch_adds_the_particle_columns() -> None:
    problem = _sphere_problem()
    evaluator = _HeldEvaluator()
    first = _recording_ga(problem)
    runtime = _runtime(
        problem,
        evaluator,
        SteadyStateStrategy()._for_driver(algorithm=first),
        termination=max_gen(3),
        max_pending=3,
    )
    swarm = _swarm(_sphere_problem())
    replacement = DirectStrategy(2)._for_driver(algorithm=swarm)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        evaluator.hold_new = True
        for _ in range(2):
            assert runtime.step() is StepStatus.ADVANCED
        runtime.request(ReplaceComponent(Position.parse("strategy"), replacement))
        evaluator.hold_new = False
        evaluator.release(evaluator.held[0])
        evaluator.release(evaluator.held[1])
        assert runtime.step() is StepStatus.WAITING
        assert first.tells == [[8], [9]]
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.refill is False
        assert swarm.asks == [1]
        assert _drive(runtime)[-1] is StepStatus.FINISHED
        assert runtime.ledger.charged == 15
        assert runtime.optimization.finish_reason == "termination"
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert {"velocity", "pbest_x", "pbest_f", "pbest_cv"} <= set(
                collection.schema
            )
    finally:
        runtime.close()


def test_switching_to_steady_state_turns_refill_on() -> None:
    problem = _sphere_problem()
    evaluator = _HeldEvaluator(delay=1)
    runtime = _runtime(
        problem,
        evaluator,
        DirectStrategy(2)._for_driver(algorithm=_swarm(_sphere_problem())),
        termination=max_gen(4),
        max_pending=2,
    )
    steady = _recording_ga(_sphere_problem())
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.refill is False
        evaluator.max_active = 0
        runtime.request(
            ReplaceComponent(
                Position.parse("strategy"),
                SteadyStateStrategy()._for_driver(algorithm=steady),
            )
        )
        refilling = 0
        while refilling < 2:
            assert runtime.step() is StepStatus.ADVANCED
            if runtime.optimization.refill:
                refilling += 1
        assert runtime.ledger.outstanding() == 2
        assert evaluator.max_active >= 2
        assert [len(request.candidate_ids) for request in evaluator.submitted[-2:]] == [
            1,
            1,
        ]
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert not {"velocity", "pbest_x", "pbest_f", "pbest_cv"} & set(
                collection.schema
            )
        assert _drive(runtime)[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_switching_to_steady_state_refuses_budget_and_promotion() -> None:
    cases = (
        (
            {"failed_trial_results": "budget"},
            lambda: SteadyStateStrategy()._for_driver(
                algorithm=_recording_ga(_sphere_problem())
            ),
        ),
        (
            {},
            lambda: SteadyStateStrategy()._for_driver(
                algorithm=_recording_ga(_sphere_problem()),
                evaluation_planner=_PromotionHolder(FidelityPromotion(next_fidelity=1)),
            ),
        ),
    )
    for options, build in cases:
        runtime = _runtime_configured(
            Optimizer(
                strategy=DirectStrategy(2)._for_driver(
                    algorithm=_recording_ga(_sphere_problem())
                ),
                initializer=RandomInitializer(8, 5),
                termination=max_gen(3),
            ),
            _sphere_problem(),
            ScriptedEvaluator(),
            max_pending=2,
            on_rejection="stop",
            **options,
        )
        try:
            assert runtime.step() is StepStatus.ADVANCED
            version = runtime.configuration_version
            runtime.request(ReplaceComponent(Position.parse("strategy"), build()))
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert runtime.optimization.refill is False
            assert runtime.configuration_version == version
        finally:
            runtime.close()


def test_a_settable_parameter_lands_and_the_refill_declaration_does_not() -> None:
    problem = _sphere_problem()
    evaluator = _HeldEvaluator()
    algorithm = _recording_ga(problem)
    strategy = SteadyStateStrategy()._for_driver(algorithm=algorithm)
    runtime = _runtime(
        problem, evaluator, strategy, termination=max_gen(3), max_pending=2
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert algorithm.probs == []
        evaluator.hold_new = True
        assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.probs == [1.0]
        runtime.request(
            SetParameter(Position.parse("strategy.algorithm.crossover"), "prob", 0.5)
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.probs == [1.0, 0.5]
        assert algorithm.tells == []
        assert runtime.ledger.outstanding() == 2
        evaluator.hold_new = False
        evaluator.release(evaluator.held[0])
        assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.tells == [[8]]
        with pytest.raises(ConfigurationError, match="does not declare") as refused:
            runtime.request(
                SetParameter(Position.parse("strategy"), "supports_async_refill", False)
            )
        assert refused.value.code == "parameter_not_settable"
        with pytest.raises(ConfigurationError) as placement:
            strategy.pending.supports_async_refill = False
        assert placement.value.code == "component_placement_changed"
        with pytest.raises(ConfigurationError) as write:
            strategy.supports_async_refill = False
        assert write.value.code == "component_write_needs_pending"
    finally:
        runtime.close()


# ---------------------------------------------------------------- the entry


def test_the_driver_entry_places_given_components_and_records_refill() -> None:
    planner = EvaluateAll()._for_driver()
    builder = TrueOnlyFeedback()
    explicit = SteadyStateStrategy()._for_driver(
        algorithm=_recording_ga(_sphere_problem()),
        evaluation_planner=planner,
        feedback_builder=builder,
    )
    assert explicit.evaluation_planner is planner
    assert explicit.feedback_builder is builder
    first = SteadyStateStrategy()._for_driver(
        algorithm=_recording_ga(_sphere_problem())
    )
    second = SteadyStateStrategy()._for_driver(
        algorithm=_recording_ga(_sphere_problem())
    )
    assert first.evaluation_planner is not second.evaluation_planner
    assert first.feedback_builder is not second.feedback_builder
    direct = DirectStrategy(1)._for_driver(algorithm=_recording_ga(_sphere_problem()))
    records = []
    for component in (direct, first):
        configuration = capture_configuration(
            build_tree(
                Optimizer(
                    strategy=component,
                    initializer=RandomInitializer(8, 5),
                    termination=max_gen(2),
                )
            )
        )
        parameters = dict(configuration[Position.parse("strategy")].parameters)
        records.append(
            (parameters["supports_async_refill"], configuration.fingerprint())
        )
    assert records[0][0] is False
    assert records[1][0] is True
    assert records[0][1] != records[1][1]
    forced = _direct_component(
        n_offspring=1,
        algorithm=_recording_ga(_sphere_problem()),
        supports_async_refill=1,
    )
    configuration = capture_configuration(
        build_tree(
            Optimizer(
                strategy=forced,
                initializer=RandomInitializer(8, 5),
                termination=max_gen(2),
            )
        )
    )
    recorded = dict(configuration[Position.parse("strategy")].parameters)[
        "supports_async_refill"
    ]
    assert recorded is True
    assert type(recorded) is bool

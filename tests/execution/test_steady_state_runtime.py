"""The steady-state strategy on a driven, refilling run."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.collection_helpers import collection_ids
from _support.driven_runtimes import strategy_runtime
from _support.evaluation_plans import ContractPlanner, PromotionHolder
from _support.feedback_fixtures import UnknownCandidateFeedback
from _support.invariants import assert_published
from _support.narrowing import root_strategy
from _support.operator_fixtures import MeanCrossover, ShiftMutation
from _support.problems import sphere_problem_bounded_by_five, sphere_value
from _support.problems import weighted_permutation_value as _tour
from _support.recording_strategies import CountingSwarm, RecordingGA, recording_ga
from _support.run_copies import run_copy
from _support.runtime_control import drive_bounded, settle_runtime
from _support.scripted_evaluators import HeldEvaluator, ScriptedEvaluator
from _support.strategy_builders import GA_OPERATOR_FIELDS, plain_ga
from _support.warnings import allows_skipped_evaluation

from saealib import (
    GA,
    CrossoverBLXAlpha,
    MutationUniform,
    SequentialSelection,
    TruncationSelection,
)
from saealib._observations import TRUE
from saealib.algorithms.genome_ga import GenomeGA
from saealib.algorithms.pso import PSO
from saealib.component.config import capture_configuration
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.crossover import OrderCrossover
from saealib.evaluators import (
    SerialEvaluator,
)
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution._driver import _Runtime
from saealib.execution._ledger import (
    EvaluationPlan,
    PlannedEvaluation,
)
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import (
    Optimizer,
    StepStatus,
)
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    NoFeedback,
    TrueOnlyFeedback,
)
from saealib.initializers import (
    GenomeInitializer,
    RandomInitializer,
)
from saealib.mutation import SwapMutation
from saealib.planning import (
    EvaluateAll,
    FidelityPromotion,
)
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem import Problem
from saealib.space import PermutationSpace
from saealib.strategies.direct import (
    DirectStrategy,
    SteadyStateStrategy,
)
from saealib.termination import max_fe, max_gen

DIM = 2
LOWER = [-5.0, -5.0]
UPPER = [5.0, 5.0]

# ------------------------------------------------------------------ problems


def _permutation_problem() -> Problem:
    space = PermutationSpace(6)
    return Problem(
        func=_tour, dim=space.dim, n_obj=1, direction=np.array([-1.0]), space=space
    )


# ---------------------------------------------------------------- components


class _WholePopulationGA(GA):
    """Declare that one proposal updates every row of the working population."""

    _requires_full_population = True


class _RefillingDirect(DirectStrategy):
    """Declare refill on a strategy that proposes its own offspring count."""

    supports_async_refill = True


def _swarm(problem: Problem) -> CountingSwarm:
    component = PSO()
    return CountingSwarm(
        w=component.w,
        c1=component.c1,
        c2=component.c2,
        v_max=component.v_max,
    )


def _genome_component(problem: Problem) -> GenomeGA:
    return GenomeGA(
        OrderCrossover(), SwapMutation(), SequentialSelection(), TruncationSelection()
    )


# ------------------------------------------------------------------- helpers


def _rows(collection: Any, *names: str) -> dict[str, Any]:
    return {
        name: np.asarray(collection.get_array(name)).round(12).tolist()
        for name in names
    }


def _assert_true_values(state: Any) -> None:
    """Check every published row against the true value of its genome."""
    seen: dict[int, tuple[list[float], float]] = {}
    for collection in (state.population, state.archive, state.pareto_archive):
        candidates = collection_ids(collection)
        assert len(set(candidates)) == len(candidates)
        genomes = np.asarray(collection.get_array("x"), dtype=float)
        values = np.asarray(collection.get_array("f"), dtype=float)[:, 0]
        np.testing.assert_allclose(values, [sphere_value(row)[0] for row in genomes])
        np.testing.assert_array_equal(
            np.asarray(collection.get_array(OBJECTIVE_SOURCE_COLUMN)),
            np.full(len(collection), OBJECTIVE_SOURCE_CODES[TRUE]),
        )
        for candidate_id, genome, value in zip(
            candidates, genomes.tolist(), values.tolist()
        ):
            row = (np.round(genome, 12).tolist(), round(value, 12))
            assert seen.setdefault(candidate_id, row) == row


# --------------------------------------------------------- driven refill runs


def test_a_steady_state_refill_tells_each_candidate_on_arrival() -> None:
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator()
    algorithm = recording_ga(problem)
    runtime = strategy_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(algorithm=algorithm),
        termination=max_gen(5),
        max_pending=3,
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator(delay=2)
    algorithm = recording_ga(problem)
    runtime = strategy_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(algorithm=algorithm),
        termination=termination,
        max_pending=4,
        **options,
    )
    gen, decision_count, charged, reason, tells = expected
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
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


def test_delivery_order_changes_same_seed_result_and_fixed_order_reproduces() -> None:
    def run(forward: bool) -> tuple[list[list[int]], list[list[float]]]:
        problem = sphere_problem_bounded_by_five()
        evaluator = HeldEvaluator()
        algorithm = RecordingGA(
            crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4),
            mutation=MutationUniform(prob=0.0),
            parent_selection=SequentialSelection(),
            survivor_selection=TruncationSelection(),
        )
        runtime = _runtime_configured(
            Optimizer(
                strategy=SteadyStateStrategy(algorithm=algorithm),
                initializer=RandomInitializer(2, 2),
                termination=max_fe(6),
            ),
            problem,
            evaluator,
            seed=11,
            max_pending=2,
        )
        try:
            assert settle_runtime(runtime) is StepStatus.ADVANCED
            evaluator.hold_new = True
            for _ in range(2):
                assert runtime.step() is StepStatus.ADVANCED
            assert len(evaluator.held) == 2
            first, second = (
                evaluator.held if forward else list(reversed(evaluator.held))
            )
            evaluator.release(first)
            assert runtime.step() is StepStatus.ADVANCED
            evaluator.release(second)
            assert runtime.step() is StepStatus.ADVANCED
            evaluator.hold_new = False
            for request_id in evaluator.held[2:]:
                evaluator.release(request_id)
            assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
            final = runtime.optimization.observation.population
            rows = np.asarray(final.get_array("x")[: len(final)], dtype=float)
            return [list(ids) for ids in algorithm.tells], rows.tolist()
        finally:
            runtime.close()

    fixed_tells, fixed_rows = run(True)
    repeat_tells, repeat_rows = run(True)
    reversed_tells, reversed_rows = run(False)
    assert fixed_tells == repeat_tells
    assert fixed_rows == repeat_rows
    assert fixed_tells != reversed_tells
    assert fixed_rows != reversed_rows


def test_a_driven_genome_ga_run_on_a_permutation_space_refills_and_drains() -> None:
    problem = _permutation_problem()
    evaluator = HeldEvaluator(delay=2)
    runtime = strategy_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(algorithm=_genome_component(_permutation_problem())),
        initializer=GenomeInitializer(8, 5),
        termination=max_gen(4),
        max_pending=3,
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.refill is True
        evaluator.max_active = 0
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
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
def test_a_driven_steady_state_refill_progresses_and_finishes(
    max_pending: int | None,
) -> None:
    problem = sphere_problem_bounded_by_five()
    evaluator = SerialEvaluator() if max_pending is None else HeldEvaluator(delay=1)
    runtime = strategy_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(
            algorithm=plain_ga(crossover=MeanCrossover(), mutation=ShiftMutation())
        ),
        termination=max_gen(4),
        max_pending=max_pending,
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        initial_archive_size = len(runtime.optimization.observation.archive)
        archive_sizes = [initial_archive_size]
        while True:
            status = runtime.step()
            if status is StepStatus.FINISHED:
                break
            if status is StepStatus.ADVANCED:
                archive_sizes.append(len(runtime.optimization.observation.archive))
        final = runtime.optimization.observation
        assert_published(final)
        assert final.gen == 4
        assert final.fe >= initial_archive_size
        assert len(final.archive) > initial_archive_size
        _assert_true_values(final)
        if max_pending == 1:
            assert archive_sizes == [8, 8, 9, 10, 11]
    finally:
        runtime.close()


def test_the_steady_state_strategy_forces_one_candidate_and_refill() -> None:
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator()
    algorithm = recording_ga(problem)
    strategy = SteadyStateStrategy(algorithm=algorithm)
    root = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
    )
    assert strategy.n_offspring == 1
    assert strategy.supports_async_refill is True
    runtime = _runtime_configured(root, problem, evaluator, seed=7, max_pending=2)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        evaluator.hold_new = True
        for _ in range(2):
            assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.asks == [1, 1]
        assert evaluator.max_active == 2
        assert runtime.ledger.outstanding() == 2
    finally:
        runtime.close()


def test_a_direct_subclass_that_declares_refill_refills() -> None:
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator(delay=1)
    algorithm = recording_ga(problem)
    component = _RefillingDirect(2, algorithm=algorithm)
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
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_the_direct_strategy_forwards_its_offspring_count() -> None:
    for n_offspring in (2, 1):
        evaluator = HeldEvaluator(delay=1)
        algorithm = recording_ga(sphere_problem_bounded_by_five())
        strategy = DirectStrategy(n_offspring, algorithm=algorithm)
        root = Optimizer(
            strategy=strategy,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(2),
        )
        parameters = dict(
            capture_configuration(build_tree(root))[
                Position.parse("strategy")
            ].parameters
        )
        assert parameters["n_offspring"] == n_offspring
        assert strategy.supports_async_refill is False
        runtime = _runtime_configured(
            root, sphere_problem_bounded_by_five(), evaluator, seed=7, max_pending=2
        )
        try:
            assert settle_runtime(runtime) is StepStatus.ADVANCED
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
        SteadyStateStrategy(algorithm=PSO())
    whole = _WholePopulationGA(
        **{name: getattr(plain_ga(), name) for name in GA_OPERATOR_FIELDS}
    )
    with pytest.raises(ConfigurationError, match="updates every row"):
        SteadyStateStrategy(algorithm=whole)
    assert DirectStrategy(1, algorithm=whole).supports_async_refill is False
    runtime = strategy_runtime(
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        DirectStrategy(1, algorithm=PSO()),
    )
    try:
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
        assert (runtime.optimization.gen, runtime.ledger.charged) == (2, 18)
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_full_population_replacement_is_rejected_at_the_commit_point() -> None:
    problem = sphere_problem_bounded_by_five()
    algorithm = recording_ga(problem)
    swarm = _swarm(sphere_problem_bounded_by_five())
    runtime = strategy_runtime(
        problem,
        SerialEvaluator(),
        SteadyStateStrategy(algorithm=algorithm),
        termination=max_gen(3),
        max_pending=None,
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(ReplaceComponent(Position.parse("strategy.algorithm"), swarm))
        assert len(algorithm.asks) == 1
        assert _check_rejected(runtime, StepStatus.ADVANCED) == "updates every row"
        assert root_strategy(runtime, SteadyStateStrategy).algorithm is algorithm
        assert swarm.asks == []
        assert len(algorithm.asks) == 2
    finally:
        runtime.close()


def test_a_rejected_full_population_replacement_keeps_the_published_algorithm() -> None:
    problem = sphere_problem_bounded_by_five()
    algorithm = recording_ga(problem)
    runtime = strategy_runtime(
        problem,
        ScriptedEvaluator(),
        SteadyStateStrategy(algorithm=algorithm),
        termination=max_gen(4),
        max_pending=2,
    )
    swarm = _swarm(sphere_problem_bounded_by_five())
    recovery = recording_ga(sphere_problem_bounded_by_five())
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        version = runtime.configuration_version
        runtime.request(ReplaceComponent(Position.parse("strategy.algorithm"), swarm))
        assert _check_rejected(runtime, StepStatus.ADVANCED) == "updates every row"
        assert root_strategy(runtime, SteadyStateStrategy).algorithm is algorithm
        assert runtime.configuration_version == version
        runtime.request(
            ReplaceComponent(Position.parse("strategy.algorithm"), recovery)
        )
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        recovery = run_copy(runtime, recovery)
        assert root_strategy(runtime, SteadyStateStrategy).algorithm is recovery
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
    problem = sphere_problem_bounded_by_five()
    runtime = strategy_runtime(
        problem,
        ScriptedEvaluator(),
        SteadyStateStrategy(algorithm=recording_ga(problem)),
        termination=max_gen(4),
        max_pending=2,
        hard_max_fe=10,
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert len(runtime.optimization.published.population) == 5
        assert runtime.ledger.charged == 8
        swarm = _swarm(sphere_problem_bounded_by_five())
        runtime.request(ReplaceComponent(Position.parse("strategy.algorithm"), swarm))
        with pytest.warns(RuntimeWarning, match="refused a change"):
            runtime.step()
        assert root_strategy(runtime, SteadyStateStrategy).algorithm is not swarm
        assert runtime.optimization.finish_reason is None
    finally:
        runtime.close()


def test_a_full_population_replacement_is_refused_with_an_empty_population() -> None:
    """The refusal precedes the empty proposal an empty population returns."""
    problem = sphere_problem_bounded_by_five()
    runtime = strategy_runtime(
        problem,
        ScriptedEvaluator(),
        SteadyStateStrategy(algorithm=recording_ga(problem)),
        initializer=RandomInitializer(8, 0),
        termination=max_gen(4),
        max_pending=2,
    )
    swarm = _swarm(sphere_problem_bounded_by_five())
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert len(runtime.optimization.published.population) == 0
        assert len(runtime.optimization.published.archive) == 8
        runtime.request(ReplaceComponent(Position.parse("strategy.algorithm"), swarm))
        with pytest.warns(RuntimeWarning, match="refused a change"):
            runtime.step()
        assert root_strategy(runtime, SteadyStateStrategy).algorithm is not swarm
        assert runtime.optimization.finish_reason == "empty_proposal"
    finally:
        runtime.close()


def _steady_component() -> Any:
    """Return the steady-state component over a recording algorithm."""
    return SteadyStateStrategy(algorithm=recording_ga(sphere_problem_bounded_by_five()))


def _partial_delivery_steady() -> Any:
    """Return the steady-state component that declares partial delivery."""
    component = _steady_component()
    component.completion = "partial_allowed"
    return component


def _promotion_steady(next_fidelity: int | None = 1) -> Any:
    """Return the steady-state component that holds a promotion planner."""
    return SteadyStateStrategy(
        algorithm=recording_ga(sphere_problem_bounded_by_five()),
        evaluation_planner=PromotionHolder(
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
            sphere_problem_bounded_by_five(),
            SerialEvaluator(),
            **options,
        )
    runtime = _runtime_configured(
        Optimizer(
            strategy=accepted(),
            initializer=RandomInitializer(8, 5),
            termination=max_gen(2),
        ),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        **accepted_options,
    )
    try:
        assert runtime.optimization.refill is True
        if finishes:
            assert runtime.optimization._refilling_run is False
            assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
            assert (runtime.optimization.gen, runtime.ledger.charged) == (2, 10)
            assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_promotion_plan_returned_by_a_planner_is_refused_before_issuing() -> None:
    problem = sphere_problem_bounded_by_five()
    planner = ContractPlanner(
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
    runtime = strategy_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(
            algorithm=recording_ga(problem), evaluation_planner=planner
        ),
        max_pending=2,
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
) -> tuple[tuple[Any, HeldEvaluator, _Runtime], tuple[Any, HeldEvaluator, _Runtime]]:
    """Return a failing and a reference refill run, each with two plans in flight."""
    failing = recording_ga(sphere_problem_bounded_by_five(), **failure)
    failing_evaluator = HeldEvaluator()
    failing_runtime = strategy_runtime(
        sphere_problem_bounded_by_five(),
        failing_evaluator,
        SteadyStateStrategy(algorithm=failing),
        termination=max_gen(3),
        max_pending=3,
    )
    reference = recording_ga(sphere_problem_bounded_by_five())
    reference_evaluator = HeldEvaluator()
    reference_runtime = strategy_runtime(
        sphere_problem_bounded_by_five(),
        reference_evaluator,
        SteadyStateStrategy(algorithm=reference),
        termination=max_gen(3),
        max_pending=3,
    )
    for runtime in (failing_runtime, reference_runtime):
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
    failing_pair: tuple[Any, HeldEvaluator, _Runtime],
    reference_pair: tuple[Any, HeldEvaluator, _Runtime],
) -> None:
    """Release the remaining holds and assert both runs end in the same state."""
    _, failing_evaluator, failing_runtime = failing_pair
    _, reference_evaluator, reference_runtime = reference_pair
    for evaluator in (failing_evaluator, reference_evaluator):
        evaluator.hold_new = False
        for request_id in evaluator.held:
            evaluator.release(request_id)
    assert drive_bounded(failing_runtime)[-1] is StepStatus.FINISHED
    assert drive_bounded(reference_runtime)[-1] is StepStatus.FINISHED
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


@allows_skipped_evaluation
def test_a_failed_request_releases_its_slot_without_a_tell_or_an_archive_row() -> None:
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator(delay=1)
    algorithm = recording_ga(problem)
    runtime = strategy_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(algorithm=algorithm),
        termination=max_gen(3),
        max_pending=2,
        on_failure="skip",
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.script[int(evaluator.submitted[-1].request_id)] = [("fail", 0)]
        assert runtime.step() is StepStatus.ADVANCED
        assert algorithm.tells == []
        assert 8 not in collection_ids(runtime.optimization.observation.archive)
        assert runtime.ledger.charged == 10
        assert algorithm.asks == [1, 1]
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
        assert algorithm.tells == [[9], [10]]
        assert 8 not in collection_ids(runtime.optimization.observation.archive)
        assert runtime.ledger.outstanding() == 0
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_builder_without_feedback_and_a_builder_naming_an_unevaluated_candidate() -> (
    None
):
    algorithm = recording_ga(sphere_problem_bounded_by_five())
    silent = strategy_runtime(
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        SteadyStateStrategy(algorithm=algorithm, feedback_builder=NoFeedback()),
        max_pending=2,
    )
    try:
        assert drive_bounded(silent)[-1] is StepStatus.FINISHED
        assert algorithm.tells == []
        assert silent.optimization.gen == 2
        assert silent.ledger.charged == 10
        assert 8 in collection_ids(silent.optimization.observation.archive)
    finally:
        silent.close()
    refusing = recording_ga(sphere_problem_bounded_by_five())
    evaluator = ScriptedEvaluator()
    runtime = strategy_runtime(
        sphere_problem_bounded_by_five(),
        evaluator,
        SteadyStateStrategy(
            algorithm=refusing, feedback_builder=UnknownCandidateFeedback()
        ),
        max_pending=2,
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator()
    first = recording_ga(problem)
    runtime = strategy_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(algorithm=first),
        termination=max_gen(4),
        max_pending=3,
    )
    second = recording_ga(sphere_problem_bounded_by_five())
    replacement = DirectStrategy(2, algorithm=second)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
        second = run_copy(runtime, replacement).algorithm
        assert type(second) is type(first)
        assert second.asks == [2]
        assert runtime.configuration_version == 1
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
        assert (runtime.optimization.gen, runtime.ledger.charged) == (4, 14)
        assert second.tells == [[10, 11], [12, 13]]
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_replacing_the_algorithm_drains_the_open_plans_before_switching() -> None:
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator()
    first = recording_ga(problem)
    runtime = strategy_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(algorithm=first),
        termination=max_gen(4),
        max_pending=3,
    )
    second = recording_ga(sphere_problem_bounded_by_five())
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
        second = run_copy(runtime, second)
        assert second.asks == [1]
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_full_population_switch_adds_the_particle_columns() -> None:
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator()
    first = recording_ga(problem)
    runtime = strategy_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(algorithm=first),
        termination=max_gen(3),
        max_pending=3,
    )
    swarm = _swarm(sphere_problem_bounded_by_five())
    replacement = DirectStrategy(2, algorithm=swarm)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
        assert swarm.asks == []
        swarm = run_copy(runtime, replacement).algorithm
        assert swarm.asks == [1]
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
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
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator(delay=1)
    runtime = strategy_runtime(
        problem,
        evaluator,
        DirectStrategy(2, algorithm=_swarm(sphere_problem_bounded_by_five())),
        termination=max_gen(4),
        max_pending=2,
    )
    steady = recording_ga(sphere_problem_bounded_by_five())
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.refill is False
        evaluator.max_active = 0
        runtime.request(
            ReplaceComponent(
                Position.parse("strategy"),
                SteadyStateStrategy(algorithm=steady),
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
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_switching_to_steady_state_refuses_budget_and_promotion() -> None:
    cases = (
        (
            {"failed_trial_results": "budget"},
            lambda: SteadyStateStrategy(
                algorithm=recording_ga(sphere_problem_bounded_by_five())
            ),
        ),
        (
            {},
            lambda: SteadyStateStrategy(
                algorithm=recording_ga(sphere_problem_bounded_by_five()),
                evaluation_planner=PromotionHolder(FidelityPromotion(next_fidelity=1)),
            ),
        ),
    )
    for options, build in cases:
        runtime = _runtime_configured(
            Optimizer(
                strategy=DirectStrategy(
                    2, algorithm=recording_ga(sphere_problem_bounded_by_five())
                ),
                initializer=RandomInitializer(8, 5),
                termination=max_gen(3),
            ),
            sphere_problem_bounded_by_five(),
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
    problem = sphere_problem_bounded_by_five()
    evaluator = HeldEvaluator()
    algorithm = recording_ga(problem)
    strategy = SteadyStateStrategy(algorithm=algorithm)
    runtime = strategy_runtime(
        problem, evaluator, strategy, termination=max_gen(3), max_pending=2
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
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
    from saealib.execution.runtime import _prepared_copy

    problem = sphere_problem_bounded_by_five()
    planner = EvaluateAll()
    builder = TrueOnlyFeedback()
    explicit = SteadyStateStrategy(
        algorithm=recording_ga(problem),
        evaluation_planner=planner,
        feedback_builder=builder,
    )
    assert explicit.evaluation_planner is planner
    assert explicit.feedback_builder is builder
    first = _prepared_copy(
        Optimizer(
            strategy=SteadyStateStrategy(algorithm=recording_ga(problem)),
            initializer=RandomInitializer(8, 5),
            termination=max_gen(2),
        ),
        problem,
    ).strategy
    second = _prepared_copy(
        Optimizer(
            strategy=SteadyStateStrategy(algorithm=recording_ga(problem)),
            initializer=RandomInitializer(8, 5),
            termination=max_gen(2),
        ),
        problem,
    ).strategy
    assert first.evaluation_planner is not second.evaluation_planner
    assert first.feedback_builder is not second.feedback_builder
    direct = DirectStrategy(1, algorithm=recording_ga(problem))
    assert direct.supports_async_refill is False
    assert first.supports_async_refill is True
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
        records.append(configuration.fingerprint())
    assert records[0] != records[1]

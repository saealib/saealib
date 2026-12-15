"""The DEAP generate/update adapter on the driven runtime."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

pytest.importorskip("deap")

from deap import base, cma, tools
from test_deap_global_random_bridge import _numpy_global_state_equals
from test_direct_runtime import FixedRows, ReversedDelivery, SplitPlanner
from test_driver import ScriptedEvaluator
from test_generation_based_runtime import _gb
from test_genome_ga_pso_runtime import _ContractFeedback, _slice_feedback
from test_individual_based_runtime import (
    _X,
    _drive,
    _fixed,
    _ga,
    _ids,
    _problem,
    _runtime,
    _same,
)
from test_pre_selection_runtime import _ps
from test_steady_state_runtime import _settle

from saealib import (
    GA,
    DirectStrategy,
    RandomInitializer,
    SequentialSelection,
    SerialEvaluator,
    SteadyStateStrategy,
    Termination,
    TruncationSelection,
    max_gen,
)
from saealib import Optimizer as PublicOptimizer
from saealib.algorithms import DeapGenerateUpdateAlgorithm
from saealib.algorithms.deap_algorithm import _DeapComponent
from saealib.component.roles import roles_of
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.component_streams import _standalone
from saealib.execution.driving import StepStatus
from saealib.execution.initializer import (
    RandomInitializer as DrivenRandom,
)
from saealib.operators import DeapCrossover, DeapMutation
from saealib.population import Population, PopulationAttribute
from saealib.problem import Problem
from saealib.strategies.direct import _direct_component


class _RecordingCma(cma.Strategy):
    """Record generated individuals and the fitness values the adapter tells."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.generated: list[list[np.ndarray]] = []
        self.told: list[list[tuple[tuple[float, ...], np.ndarray]]] = []

    def generate(self, ind_init: Any) -> Any:
        individuals = super().generate(ind_init)
        self.generated.append(
            [np.asarray(individual, dtype=float).copy() for individual in individuals]
        )
        return individuals

    def update(self, population: Any) -> None:
        self.told.append(
            [
                (
                    tuple(float(value) for value in individual.fitness.values),
                    np.asarray(individual, dtype=float).copy(),
                )
                for individual in population
            ]
        )
        super().update(population)


class _FixedCma(cma.Strategy):
    """Generate from a fixed numpy global state on every call."""

    def generate(self, ind_init: Any) -> Any:
        saved = np.random.get_state()  # noqa: NPY002
        np.random.seed(777)  # noqa: NPY002
        try:
            return super().generate(ind_init)
        finally:
            np.random.set_state(saved)  # noqa: NPY002


class _SeedCma(cma.Strategy):
    """Record the numpy global state seen by every generate call."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.states: list[tuple[Any, ...]] = []

    def generate(self, ind_init: Any) -> Any:
        self.states.append(np.random.get_state())  # noqa: NPY002
        return super().generate(ind_init)


class _FailingCma(cma.Strategy):
    """Draw from numpy's global state and then fail generation."""

    def generate(self, ind_init: Any) -> Any:
        del ind_init
        np.random.random()  # noqa: NPY002
        raise RuntimeError("the generation failed")


class _StaticStrategy:
    """Return prepared rows, or no rows, from every generate call."""

    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows

    def generate(self, ind_init: Any) -> list[Any]:
        return [ind_init(row) for row in self.rows]

    def update(self, population: Any) -> None:
        del population


def _assert_told_matches(
    population: Any, recording: _RecordingCma, problem: Problem
) -> None:
    assert len(recording.told) == 1
    assert len(recording.told[0]) == len(population)
    for row, (values, x) in enumerate(recording.told[0]):
        np.testing.assert_array_equal(x, population.get_array("x")[row])
        assert values == pytest.approx(tuple(float(value) for value in problem.func(x)))


def test_direct_cma_run_completes_with_counts_and_population_replacement() -> None:
    problem = _problem()
    strategy = _RecordingCma([0.3, 0.3], 1.0, lambda_=4)
    algorithm = DeapGenerateUpdateAlgorithm(strategy)._for_driver(problem=problem)
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=algorithm),
        evaluator,
        initializer=FixedRows(_X.tolist()),
        termination=max_gen(2),
        seed=5,
    ) as run:
        assert algorithm._fitness_class is None
        assert run.step() is StepStatus.ADVANCED
        assert algorithm._fitness_class is None
        initial = run.observation
        assert len(initial.population) == 8
        np.testing.assert_array_equal(
            initial.population.get_array("deap_idx"),
            np.full(8, -1, dtype=np.int64),
        )
        np.testing.assert_array_equal(
            initial.archive.get_array("deap_idx"),
            np.full(8, -1, dtype=np.int64),
        )
        assert run.step() is StepStatus.ADVANCED
        assert algorithm._fitness_class is not None
        first = run.observation
        assert (first.gen, first.fe, run.decision_count) == (1, 12, 1)
        assert len(first.population) == 4
        np.testing.assert_array_equal(
            first.population.get_array("deap_idx"), np.arange(4, dtype=np.int64)
        )
        np.testing.assert_array_equal(
            first.population.get_array("x"),
            np.asarray(strategy.generated[-1], dtype=float),
        )
        np.testing.assert_array_equal(
            first.population.get_array("id"),
            evaluator.submitted[-1].candidate_ids,
        )
        _assert_told_matches(first.population, strategy, problem)
        np.testing.assert_array_equal(
            first.archive.get_array("deap_idx"),
            np.full(len(first.archive), -1, dtype=np.int64),
        )
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
        final = run.observation
        assert (final.gen, final.fe, run.decision_count) == (2, 16, 2)
        assert len(final.population) == 4


@pytest.mark.parametrize("requested", [2, 7])
def test_requested_offspring_count_does_not_change_the_cma_batch(
    requested: int,
) -> None:
    problem = _problem()
    algorithm = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
    )._for_driver(problem=problem)
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _direct_component(n_offspring=requested, algorithm=algorithm),
        evaluator,
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(2),
        seed=5,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        observation = run.observation
        assert (observation.gen, observation.fe, run.decision_count) == (2, 12, 2)
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            4,
            4,
            4,
        ]


def test_pre_selection_requires_opt_in_for_partial_deap_tell() -> None:
    problem = _problem()
    refused = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
    )._for_driver(problem=problem)
    with _runtime(
        problem,
        _ps(problem, algorithm=refused, n_candidates=4, n_select=2),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        ids = _ids(run.observation.population)
        with pytest.raises(
            ConfigurationError, match="received 2 of 4 generated candidates"
        ):
            run.step()
        assert (run.ledger.charged, run.observation.gen) == (6, 0)
        assert _ids(run.observation.population) == ids

    recording = _RecordingCma([0.3, 0.3], 1.0, lambda_=4)
    allowed = DeapGenerateUpdateAlgorithm(
        recording, allow_partial_tell=True
    )._for_driver(problem=problem)
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _ps(problem, algorithm=allowed, n_candidates=4, n_select=2),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        observation = run.observation
        assert (observation.gen, observation.fe, run.decision_count) == (1, 6, 1)
        assert len(observation.population) == 2
        indices = observation.population.get_array("deap_idx")
        np.testing.assert_array_equal(
            observation.population.get_array("x"),
            np.asarray(
                [recording.generated[-1][int(index)] for index in indices],
                dtype=float,
            ),
        )
        np.testing.assert_array_equal(
            np.sort(observation.population.get_array("id")),
            np.sort(evaluator.submitted[-1].candidate_ids),
        )
        _assert_told_matches(observation.population, recording, problem)


def test_hard_budget_refuses_direct_before_issuing_and_caps_pre_selection() -> None:
    problem = _problem()
    direct_evaluator = ScriptedEvaluator()
    direct = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
    )._for_driver(problem=problem)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=direct),
        direct_evaluator,
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(2),
        seed=5,
        hard_max_fe=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert (run.ledger.charged, len(direct_evaluator.submitted)) == (4, 1)
        with pytest.raises(
            ValidationError,
            match="the plan evaluates 4 rows and the trial may evaluate 1",
        ):
            run.step()
        assert (run.ledger.charged, len(direct_evaluator.submitted)) == (4, 1)
        assert (run.observation.gen, run.decision_count) == (0, 0)

    capped_evaluator = ScriptedEvaluator()
    capped = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.3, 0.3], 1.0, lambda_=4), allow_partial_tell=True
    )._for_driver(problem=problem)
    with _runtime(
        problem,
        _ps(problem, algorithm=capped, n_candidates=4, n_select=3),
        capped_evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=11,
        hard_max_fe=6,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        observation = run.observation
        assert (run.finish_reason, observation.gen, run.ledger.charged) == (
            "hard_max_fe",
            1,
            6,
        )
        assert len(observation.population) == 2
        assert [
            len(request.candidate_ids) for request in capped_evaluator.submitted
        ] == [4, 2]

    refused_evaluator = ScriptedEvaluator()
    refused = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
    )._for_driver(problem=problem)
    with _runtime(
        problem,
        _ps(problem, algorithm=refused, n_candidates=4, n_select=3),
        refused_evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=11,
        hard_max_fe=6,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(
            ConfigurationError, match="received 2 of 4 generated candidates"
        ):
            run.step()
        assert (run.ledger.charged, run.observation.gen) == (6, 0)
        assert [
            len(request.candidate_ids) for request in refused_evaluator.submitted
        ] == [4, 2]


def test_driven_deap_matches_public_run_on_fixed_inputs(monkeypatch: Any) -> None:
    problem = _problem()
    public_evaluator = ScriptedEvaluator()
    _fixed(monkeypatch)
    public = (
        PublicOptimizer(problem, seed=11)
        .set_initializer(RandomInitializer(4, 4, seed=11))
        .set_algorithm(
            DeapGenerateUpdateAlgorithm(_FixedCma([0.3, 0.3], 1.0, lambda_=4))
        )
        .set_strategy(DirectStrategy())
        .set_evaluator(public_evaluator)
        .set_termination(Termination(max_gen(2)))
    )
    public_state = public.run()
    driven_evaluator = ScriptedEvaluator()
    algorithm = DeapGenerateUpdateAlgorithm(
        _FixedCma([0.3, 0.3], 1.0, lambda_=4)
    )._for_driver(problem=problem)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=algorithm),
        driven_evaluator,
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(2),
        seed=11,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        observation = run.observation
        assert (observation.gen, observation.fe, run.decision_count) == (
            public_state.gen,
            public_state.fe,
            public_state.decision_count,
        )
        assert [r.candidate_ids.tolist() for r in driven_evaluator.submitted[1:]] == [
            r.candidate_ids.tolist() for r in public_evaluator.submitted
        ]
        columns = ("x", "f", "g", "cv", "objective_source", "deap_idx")
        _same(observation.population, public_state.population, columns)
        for name in ("archive", "pareto_archive"):
            _same(getattr(observation, name), getattr(public_state, name), columns)


def test_engine_seed_comes_from_position_stream_and_global_state_restores() -> None:
    problem = _problem()
    recording = _SeedCma([0.3, 0.3], 1.0, lambda_=4)
    algorithm = DeapGenerateUpdateAlgorithm(recording)._for_driver(problem=problem)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=algorithm),
        SerialEvaluator(),
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(2),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        stream = run.streams.stream(run.tree.position_of(algorithm))
        expected = copy.deepcopy(stream)
        seed = int(expected.integers(0, 2**32))
        expected_stream_state = expected.bit_generator.state
        np.random.seed(123)  # noqa: NPY002
        before = np.random.get_state()  # noqa: NPY002
        assert run.step() is StepStatus.ADVANCED
        assert _numpy_global_state_equals(np.random.get_state(), before)  # noqa: NPY002
        assert len(recording.states) == 1
        assert _numpy_global_state_equals(
            recording.states[0], np.random.RandomState(seed).get_state()
        )
        assert stream.bit_generator.state == expected_stream_state

    failing = DeapGenerateUpdateAlgorithm(
        _FailingCma([0.3, 0.3], 1.0, lambda_=4)
    )._for_driver(problem=problem)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=failing),
        SerialEvaluator(),
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(2),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        np.random.seed(321)  # noqa: NPY002
        before = np.random.get_state()  # noqa: NPY002
        with pytest.raises(RuntimeError, match="the generation failed"):
            run.step()
        assert _numpy_global_state_equals(np.random.get_state(), before)  # noqa: NPY002


def test_driven_ask_repairs_candidates_and_told_individuals(
    monkeypatch: Any,
) -> None:
    problem = _problem()
    monkeypatch.setattr(
        problem, "repair", lambda values: np.asarray(values, dtype=float) + 1.0
    )
    strategy = _RecordingCma([10.0, 10.0], 1.0, lambda_=4)
    algorithm = DeapGenerateUpdateAlgorithm(strategy)._for_driver(problem=problem)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=algorithm),
        SerialEvaluator(),
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(1),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        observation = run.observation
        raw = np.asarray(strategy.generated[-1], dtype=float)
        assert np.any((raw < -5.0) | (raw > 5.0))
        repaired = np.clip(raw, -5.0, 5.0) + 1.0
        np.testing.assert_array_equal(observation.population.get_array("x"), repaired)
        _assert_told_matches(observation.population, strategy, problem)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "The DEAP strategy generated no individuals"),
        (
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            r"The DEAP strategy generated shape \(2, 3\); expected \(n, 2\)",
        ),
        (
            [[1.0, 2.0], [3.0]],
            "The DEAP strategy generated invalid individuals",
        ),
    ],
)
def test_driven_ask_refuses_empty_and_wrong_shape_generation(
    rows: list[Any], message: str
) -> None:
    problem = _problem()
    algorithm = DeapGenerateUpdateAlgorithm(_StaticStrategy(rows))._for_driver(
        problem=problem
    )
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=algorithm),
        SerialEvaluator(),
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(1),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError, match=message):
            run.step()
        assert (run.ledger.charged, run.observation.gen) == (4, 0)


def test_refill_refuses_deap_algorithm_at_construction_and_replacement() -> None:
    problem = _problem()
    with pytest.raises(ConfigurationError, match="single pending ask"):
        SteadyStateStrategy()._for_driver(
            algorithm=DeapGenerateUpdateAlgorithm(
                cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
            )._for_driver(problem=problem)
        )
    first = _ga(problem)
    strategy = SteadyStateStrategy()._for_driver(algorithm=first)
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        strategy,
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(3),
        seed=7,
    ) as run:
        assert _settle(run) is StepStatus.ADVANCED
        replacement = DeapGenerateUpdateAlgorithm(
            cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
        )._for_driver(problem=problem)
        charged = run.ledger.charged
        submitted = len(evaluator.submitted)
        run.request(ReplaceComponent(run.tree.position_of(first), replacement))
        with pytest.raises(ConfigurationError, match="single pending ask"):
            run.step()
        assert (run.ledger.charged, len(evaluator.submitted)) == (charged, submitted)


def test_driven_deap_ask_checks_the_problem_when_called_directly() -> None:
    multi_objective = Problem(
        func=lambda x: np.asarray([float(np.sum(x)), float(np.sum(x))]),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    constraints = _problem(constrained=True)
    for problem in (constraints, multi_objective):
        component = _DeapComponent(
            strategy=cma.Strategy([0.3, 0.3], 1.0, lambda_=4),
            allow_partial_tell=False,
        )
        population = Population(
            [
                PopulationAttribute("x", float, (problem.dim,), default=np.nan),
                PopulationAttribute("deap_idx", np.int64, (), default=-1),
            ],
            init_capacity=4,
        )
        with (
            _standalone(component, problem, seed=5),
            pytest.raises(ConfigurationError, match="DeapGenerateUpdateAlgorithm"),
        ):
            component.ask(population, None, n_offspring=4, comparator=None)


def test_generation_based_deap_run_completes() -> None:
    problem = _problem()
    strategy = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
    )._for_driver(problem=problem)
    with _runtime(
        problem,
        _gb(problem, gen_ctrl=2, algorithm=strategy),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=23,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        observation = run.observation
        assert (observation.gen, run.decision_count) == (3, 1)
        assert len(observation.population) == 4
        np.testing.assert_array_equal(
            observation.population.get_array("deap_idx"), np.arange(4, dtype=np.int64)
        )
        np.testing.assert_allclose(
            observation.archive.get_array("f")[:, 0],
            [float(problem.func(row)[0]) for row in observation.archive.get_array("x")],
        )


def test_column_roles_subclass_and_problem_checks() -> None:
    problem = _problem()
    public = DeapGenerateUpdateAlgorithm(cma.Strategy([0.3, 0.3], 1.0, lambda_=4))
    with pytest.raises(ConfigurationError, match="algorithm"):
        _direct_component(n_offspring=4, algorithm=public)
    component = public._for_driver(problem=problem)
    assert [role.name for role in roles_of(type(component))] == [
        "algorithm",
        "column_declaration",
    ]
    assert not hasattr(component, "contract")
    assert component._fitness_class is None
    attributes = component.get_required_attrs(problem)
    assert len(attributes) == 1
    column = attributes[0]
    assert (column.name, column.dtype, column.shape, column.default) == (
        "deap_idx",
        np.int64,
        (),
        -1,
    )
    assert component._fitness_class is None

    class Derived(DeapGenerateUpdateAlgorithm):
        pass

    with pytest.raises(ConfigurationError, match="_for_driver"):
        Derived(cma.Strategy([0.3, 0.3], 1.0, lambda_=4))._for_driver(problem=problem)
    multi_objective = Problem(
        func=lambda x: np.asarray([float(np.sum(x)), float(np.sum(x))]),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    for unsupported in (_problem(constrained=True), multi_objective):
        with pytest.raises(ConfigurationError, match="DeapGenerateUpdateAlgorithm"):
            DeapGenerateUpdateAlgorithm(
                cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
            )._for_driver(problem=unsupported)
        with pytest.raises(ConfigurationError, match="DeapGenerateUpdateAlgorithm"):
            component.get_required_attrs(unsupported)
    assert component._fitness_class is None


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        (lambda count: np.zeros(count, dtype=np.int64), "duplicate positions"),
        (
            lambda count: np.arange(count, dtype=np.int64) + 99,
            "outside the generated population",
        ),
        (
            lambda count: -np.arange(1, count + 1, dtype=np.int64),
            "outside the generated population",
        ),
    ],
)
def test_driven_tell_rejects_invalid_deap_index(corruption: Any, message: str) -> None:
    problem = _problem()

    def corrupt(result: Any, candidates: Any) -> Any:
        candidates.update_array("deap_idx", corruption(len(candidates)))
        return result

    algorithm = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
    )._for_driver(problem=problem)
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _direct_component(
            n_offspring=4,
            algorithm=algorithm,
            feedback_builder=_ContractFeedback(corrupt),
        ),
        evaluator,
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(1),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError, match=message):
            run.step()
        assert (run.ledger.charged, run.observation.gen) == (8, 0)


def test_split_reversed_delivery_keeps_deap_index_mapping_and_order() -> None:
    problem = _problem()
    returned: list[list[int]] = []

    def reverse(result: Any, candidates: Any) -> Any:
        del candidates
        reversed_result = _slice_feedback(result, slice(None, None, -1))
        returned.append(
            np.asarray(reversed_result.candidate_ids, dtype=np.int64).tolist()
        )
        return reversed_result

    observations: dict[str, Any] = {}
    for mode in ("sync", "reversed"):
        evaluator = ReversedDelivery() if mode == "reversed" else ScriptedEvaluator()
        options: dict[str, Any] = {}
        if mode == "reversed":
            options = {
                "evaluation_planner": SplitPlanner(),
                "feedback_builder": _ContractFeedback(reverse),
            }
        algorithm = DeapGenerateUpdateAlgorithm(
            cma.Strategy([0.3, 0.3], 1.0, lambda_=4)
        )._for_driver(problem=problem)
        with _runtime(
            problem,
            _direct_component(n_offspring=4, algorithm=algorithm, **options),
            evaluator,
            initializer=FixedRows(_X[:4].tolist()),
            termination=max_gen(2),
            seed=23,
            **({"max_pending": 2} if mode == "reversed" else {}),
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            if mode == "reversed":
                evaluator.reverse = True
                delivered = evaluator
            assert _drive(run)[-1] is StepStatus.FINISHED
            observations[mode] = run.observation
        if mode == "reversed":
            assert delivered.delivered == [1, 2, 4, 3, 5, 6]

    assert returned == [[7, 6, 5, 4], [11, 10, 9, 8]]
    reversed_observation = observations["reversed"]
    sync_observation = observations["sync"]
    assert (
        (reversed_observation.gen, reversed_observation.fe)
        == (
            sync_observation.gen,
            sync_observation.fe,
        )
        == (2, 12)
    )
    for name in ("id", "x", "f", "deap_idx"):
        np.testing.assert_array_equal(
            reversed_observation.population.get_array(name),
            sync_observation.population.get_array(name)[::-1],
        )


def test_deap_operators_run_on_driven_ga_with_runtime_prob_update() -> None:
    problem = _problem()
    lower = list(problem.lb)
    upper = list(problem.ub)
    toolbox = base.Toolbox()
    toolbox.register(
        "mate", tools.cxSimulatedBinaryBounded, eta=10.0, low=lower, up=upper
    )
    toolbox.register(
        "mutate",
        tools.mutPolynomialBounded,
        eta=15.0,
        low=lower,
        up=upper,
        indpb=0.5,
    )
    algorithm = GA(
        DeapCrossover(toolbox.mate),
        DeapMutation(toolbox.mutate),
        SequentialSelection(),
        TruncationSelection(),
    )._for_driver(problem=problem)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=algorithm),
        SerialEvaluator(),
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(2),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        run.request(
            SetParameter(run.tree.position_of(algorithm.crossover), "prob", 0.25)
        )
        assert run.step() is StepStatus.ADVANCED
        assert algorithm.crossover.prob == 0.25
        with pytest.raises(ConfigurationError) as refused:
            run.request(
                SetParameter(run.tree.position_of(algorithm.mutation), "prob", 0.5)
            )
        assert refused.value.code == "parameter_not_settable"
        assert algorithm.mutation.prob == 1.0
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert np.isfinite(run.observation.population.get_array("f")).all()

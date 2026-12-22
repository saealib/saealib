"""Tests for the optional DEAP generate/update adapter."""

from __future__ import annotations

import builtins
import random
from typing import Any, cast

import numpy as np
import pytest

from saealib.problem.constraint import InequalityConstraint

deap = pytest.importorskip("deap")

from _algorithm_boundary import StandaloneState  # noqa: E402
from _algorithm_boundary import ask as algorithm_ask  # noqa: E402
from _algorithm_boundary import tell as algorithm_tell  # noqa: E402
from _support.narrowing import random_state_tuple  # noqa: E402
from deap import cma  # noqa: E402
from test_deap_global_random_bridge import (  # noqa: E402
    _numpy_global_state_equals,
)

from saealib.algorithms import DeapGenerateUpdateAlgorithm  # noqa: E402
from saealib.comparators import SingleObjectiveComparator  # noqa: E402
from saealib.exceptions import ConfigurationError  # noqa: E402
from saealib.population import (  # noqa: E402
    Archive,
    ParetoArchive,
    Population,
    PopulationAttribute,
)
from saealib.problem import Problem  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_global_rngs() -> Any:
    python_state = random.getstate()
    numpy_state = np.random.get_state()  # noqa: NPY002
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)  # noqa: NPY002


class _Provider:
    def dispatch(self, event: object) -> None:
        del event


def _problem(dim: int = 3) -> Problem:
    return Problem(
        func=lambda x: np.array([np.sum(np.asarray(x) ** 2)]),
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=np.full(dim, -5.0).tolist(),
        ub=np.full(dim, 5.0).tolist(),
        comparator=SingleObjectiveComparator(direction=-1.0),
    )


def _state(
    algo: DeapGenerateUpdateAlgorithm, problem: Problem, seed: int
) -> StandaloneState:
    attrs = [
        PopulationAttribute("x", float, (problem.dim,), default=np.nan),
        PopulationAttribute("f", float, (1,), default=np.nan),
        PopulationAttribute("g", float, (0,), default=0.0),
        PopulationAttribute("cv", float, (), default=0.0),
        PopulationAttribute("objective_source", np.uint8, (), default=0),
        *algo.get_required_attrs(problem),
    ]
    population = Population(attrs, init_capacity=8)
    rng = np.random.default_rng(seed)
    x = rng.uniform(problem.lb, problem.ub, size=(8, problem.dim))
    population.extend({"x": x, "f": np.array([[problem.func(row)[0]] for row in x])})
    archive = Archive(attrs, init_capacity=8)
    pareto_archive = ParetoArchive(attrs, init_capacity=8, direction=problem.direction)
    return StandaloneState(
        problem=problem,
        population=population,
        archive=archive,
        pareto_archive=pareto_archive,
        rng=np.random.default_rng(seed),
    )


def _run(
    seed: int, rounds: int = 8
) -> tuple[np.ndarray, list[float], np.ndarray, np.ndarray]:
    problem = _problem()
    algo = DeapGenerateUpdateAlgorithm(
        cma.Strategy([3.0] * problem.dim, 1.0, lambda_=8)
    )
    state = _state(algo, problem, seed)
    provider = _Provider()
    best: list[float] = []
    last_x = np.empty((0, problem.dim))
    for _ in range(rounds):
        offspring = algorithm_ask(algo, state, provider)
        last_x = offspring.get_array("x").copy()
        offspring.update_array(
            "f", np.array([problem.func(row) for row in offspring.x])
        )
        best.append(float(np.min(offspring.get_array("f"))))
        algorithm_tell(algo, state, offspring, provider)
    centroid = np.asarray(algo._working_strategy.centroid, dtype=float).copy()
    return state.population.get_array("x").copy(), best, last_x, centroid


def test_strategy_optimizes_and_population_is_replaced_by_told_offspring():
    x, best, last_x, centroid = _run(7, rounds=10)
    assert np.isfinite(x).all()
    assert len(x) == 8
    assert min(best[2:]) < best[0]
    np.testing.assert_array_equal(x, last_x)
    assert np.linalg.norm(centroid) < np.linalg.norm(np.full(3, 3.0))


def test_same_seed_reproduces_and_different_seed_changes_result():
    first, _, _, _ = _run(11)
    second, _, _, _ = _run(11)
    third, _, _, _ = _run(12)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, third)


class _BothGlobalsStrategy:
    def __init__(self) -> None:
        self.generate_draws: list[tuple[float, float]] = []
        self.update_draws: list[tuple[float, float]] = []
        self.fail_generate = False
        self.fail_update = False

    def generate(self, ind_init: Any) -> Any:
        def rows() -> Any:
            for index in range(2):
                draw = (random.random(), float(np.random.random()))  # noqa: NPY002
                if self.fail_generate and index == 1:
                    raise RuntimeError("the generation failed")
                self.generate_draws.append(draw)
                yield ind_init(np.asarray([draw[0], draw[1], draw[0]], dtype=float))

        return rows()

    def update(self, population: Any) -> None:
        del population
        self.update_draws.append(
            (random.random(), float(np.random.random()))  # noqa: NPY002
        )
        if self.fail_update:
            raise RuntimeError("the update failed")


def _both_globals_draws(run_seed: int, initial_state: int) -> tuple[Any, Any]:
    problem = _problem()
    strategy = _BothGlobalsStrategy()
    algo = DeapGenerateUpdateAlgorithm(cast(Any, strategy))
    state = _state(algo, problem, run_seed)
    random.seed(initial_state)
    np.random.seed(initial_state)  # noqa: NPY002
    python_before = random.getstate()
    numpy_before = random_state_tuple(np.random.get_state())  # noqa: NPY002
    offspring = algorithm_ask(algo, state, _Provider())
    assert random.getstate() == python_before
    assert _numpy_global_state_equals(
        random_state_tuple(np.random.get_state()),  # noqa: NPY002
        numpy_before,
    )
    offspring.update_array("f", np.array([problem.func(row) for row in offspring.x]))
    algorithm_tell(algo, state, offspring, _Provider())
    assert random.getstate() == python_before
    assert _numpy_global_state_equals(
        random_state_tuple(np.random.get_state()),  # noqa: NPY002
        numpy_before,
    )
    working = algo._working_strategy
    assert isinstance(working, _BothGlobalsStrategy)
    return working.generate_draws, working.update_draws


def test_generate_and_update_seed_and_restore_both_globals() -> None:
    first = _both_globals_draws(11, 101)
    same = _both_globals_draws(11, 202)
    other = _both_globals_draws(12, 101)
    assert first == same
    assert first[0] != other[0]
    assert first[1] != other[1]
    assert first[0] and first[1]


@pytest.mark.parametrize("mode", ["generate", "update"])
def test_generate_and_update_restore_both_globals_when_the_strategy_raises(
    mode: str,
) -> None:
    problem = _problem()
    strategy = _BothGlobalsStrategy()
    if mode == "generate":
        strategy.fail_generate = True
    else:
        strategy.fail_update = True
    algo = DeapGenerateUpdateAlgorithm(cast(Any, strategy))
    state = _state(algo, problem, 7)

    def check_restored(call: Any) -> None:
        random.seed(303)
        np.random.seed(303)  # noqa: NPY002
        python_before = random.getstate()
        numpy_before = random_state_tuple(np.random.get_state())  # noqa: NPY002
        with pytest.raises(RuntimeError, match="failed"):
            call()
        assert random.getstate() == python_before
        assert _numpy_global_state_equals(
            random_state_tuple(np.random.get_state()),  # noqa: NPY002
            numpy_before,
        )

    if mode == "generate":
        check_restored(lambda: algorithm_ask(algo, state, _Provider()))
    else:
        offspring = algorithm_ask(algo, state, _Provider())
        offspring.update_array(
            "f", np.array([problem.func(row) for row in offspring.x])
        )
        check_restored(lambda: algorithm_tell(algo, state, offspring, _Provider()))


def test_partial_tell_is_rejected_by_default():
    problem = _problem()
    algo = DeapGenerateUpdateAlgorithm(cma.Strategy([0.0] * problem.dim, 1.0))
    state = _state(algo, problem, 3)
    offspring = algorithm_ask(algo, state)
    offspring.update_array("f", np.array([problem.func(row) for row in offspring.x]))
    with pytest.raises(ConfigurationError, match="received"):
        algorithm_tell(algo, state, offspring.extract(np.arange(len(offspring) - 1)))


def test_deap_tell_preserves_objective_source_column():
    problem = _problem()
    algo = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.0] * problem.dim, 1.0, lambda_=8)
    )
    state = _state(algo, problem, 5)
    offspring = algorithm_ask(algo, state)
    offspring.update_array("f", np.array([problem.func(row) for row in offspring.x]))
    sources = (np.arange(len(offspring)) % 2).astype(np.uint8)
    offspring.update_array("objective_source", sources)

    algorithm_tell(algo, state, offspring)

    np.testing.assert_array_equal(
        state.population.get_array("objective_source"), sources
    )


def test_missing_deap_has_install_command(monkeypatch: pytest.MonkeyPatch):
    real_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "deap":
            raise ImportError("blocked")
        del args, kwargs
        return real_import(name)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ImportError, match=r"pip install.*deap"):
        DeapGenerateUpdateAlgorithm(cast(Any, object()))


def _constrained_problem() -> Problem:
    return Problem(
        func=lambda x: np.array([np.sum(np.asarray(x) ** 2)]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        constraints=[
            InequalityConstraint(lambda x: float(np.sum(np.asarray(x))) - 0.5)
        ],
    )


def _multi_objective_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray(x),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )


@pytest.mark.parametrize(
    "problem", [_constrained_problem(), _multi_objective_problem()]
)
def test_an_unsupported_deap_problem_is_refused_by_the_declaration(problem: Problem):
    algo = DeapGenerateUpdateAlgorithm(
        cma.Strategy([3.0] * problem.dim, 1.0, lambda_=8)
    )
    with pytest.raises(ConfigurationError):
        algo.check_problem(problem, 8)
    assert algo._fitness_class is None


def test_the_deap_fitness_type_is_created_on_the_ask_path():
    problem = _problem()
    algo = DeapGenerateUpdateAlgorithm(
        cma.Strategy([3.0] * problem.dim, 1.0, lambda_=8)
    )
    state = _state(algo, problem, 3)
    assert algo._fitness_class is None
    algorithm_ask(algo, state, _Provider())
    assert algo._fitness_class is not None

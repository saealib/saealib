"""Checkpoint round trips preserve initializer column metadata."""

from __future__ import annotations

import pickle

import numpy as np

from saealib import GA, GenomeInitializer, LHSInitializer, Termination, max_gen
from saealib.context import OptimizationState
from saealib.core.state import RUNTIME_BASE_COLUMNS
from saealib.operators import (
    CrossoverBLXAlpha,
    MutationUniform,
    SequentialSelection,
    TruncationSelection,
)
from saealib.optimizer import Optimizer
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.strategies import DirectStrategy


def _sphere(x: np.ndarray) -> np.ndarray:
    return np.array([float(np.sum(np.asarray(x) ** 2))])


def _problem() -> Problem:
    return Problem(
        func=_sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def _initial_state(initializer, algorithm=None) -> OptimizationState:
    optimizer = (
        Optimizer(_problem())
        .set_initializer(initializer)
        .set_algorithm(
            algorithm
            or GA(
                CrossoverBLXAlpha(0.9, 0.4),
                MutationUniform(0.1),
                SequentialSelection(),
                TruncationSelection(),
            )
        )
        .set_strategy(DirectStrategy())
        .set_termination(Termination(max_gen(1)))
    )
    return next(optimizer.iterate())


def test_base_columns_survive_a_portable_checkpoint(tmp_path) -> None:
    state = _initial_state(LHSInitializer(4, 4))
    path = tmp_path / "state"
    state.save(path)

    loaded = OptimizationState.load(path, _problem())

    assert loaded.get_state(RUNTIME_BASE_COLUMNS) == [
        "cv",
        "f",
        "g",
        "id",
        "objective_source",
        "x",
    ]


def test_base_columns_survive_a_pickle_round_trip() -> None:
    state = _initial_state(GenomeInitializer(4, 4))

    restored = pickle.loads(pickle.dumps(state))

    assert restored.get_state(RUNTIME_BASE_COLUMNS) == [
        "cv",
        "f",
        "g",
        "id",
        "objective_source",
    ]


def test_a_state_without_the_record_loads_and_reports_no_base_columns(
    tmp_path,
) -> None:
    problem = _problem()
    attrs = [
        PopulationAttribute("x", np.float64, (problem.dim,), default=np.nan),
        PopulationAttribute("f", np.float64, (problem.n_obj,), default=np.nan),
        PopulationAttribute("g", np.float64, (problem.n_constraints,), default=0.0),
        PopulationAttribute("cv", np.float64, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    population = Population(attrs, 4)
    state = OptimizationState(
        problem=problem,
        population=population,
        archive=Archive(attrs, 4),
        pareto_archive=ParetoArchive(attrs, 4, direction=problem.direction),
        rng=np.random.default_rng(0),
    )
    path = tmp_path / "state"
    state.save(path)

    loaded = OptimizationState.load(path, problem)

    try:
        loaded.get_state(RUNTIME_BASE_COLUMNS)
    except KeyError:
        assert True
    else:
        raise AssertionError("unexpected base-column state record")

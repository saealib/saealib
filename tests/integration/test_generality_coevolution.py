"""Cooperative optimization can coordinate through public runtime observations."""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pytest

from saealib import DirectStrategy, Problem, max_fe
from saealib.algorithms.pso import PSO
from saealib.execution.driving import Optimizer
from saealib.initializers import LHSInitializer

DIMENSION = 4
COORDINATE_BLOCKS = ((0, 1), (2, 3))
TARGET = 0.3
EVALUATION_BUDGET = 40


def _objective(vector: np.ndarray) -> float:
    return float(np.sum((vector - TARGET) ** 2))


class _SharedVector:
    def __init__(self) -> None:
        self.values = np.zeros(DIMENSION, dtype=np.float64)

    def candidate(self, coordinates: tuple[int, ...], values: np.ndarray) -> np.ndarray:
        full = self.values.copy()
        full[list(coordinates)] = values
        return full

    def replace(self, coordinates: tuple[int, ...], values: np.ndarray) -> None:
        self.values[list(coordinates)] = values


def _block_optimizer(
    shared: _SharedVector, coordinates: tuple[int, ...], seed: int
) -> Optimizer:
    def evaluate(row: np.ndarray) -> np.ndarray:
        return np.asarray([_objective(shared.candidate(coordinates, row))])

    problem = Problem(
        func=evaluate,
        dim=len(coordinates),
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0] * len(coordinates),
        ub=[1.0] * len(coordinates),
    )
    return Optimizer(
        problem,
        strategy=DirectStrategy(n_offspring=4, algorithm=PSO()),
        initializer=LHSInitializer(4, 2, seed),
        termination=max_fe(EVALUATION_BUDGET),
    )


def _replace_with_best(shared, coordinates, state) -> None:
    if len(state.archive) == 0:
        return
    order = state.comparator.sort_population(state.archive)
    shared.replace(coordinates, state.archive.get_array("x")[order[0]])


def test_coevolution_optimizes_all_coordinate_blocks(checked_runtime) -> None:
    shared = _SharedVector()
    optimizers = [
        _block_optimizer(shared, block, 11 + index)
        for index, block in enumerate(COORDINATE_BLOCKS)
    ]
    with ExitStack() as stack:
        runtimes = [
            stack.enter_context(checked_runtime(optimizer, seed=11 + index))
            for index, optimizer in enumerate(optimizers)
        ]
        iterators = [runtime.iterate() for runtime in runtimes]
        states = []
        trace = [_objective(shared.values)]
        live = [True] * len(iterators)
        with pytest.warns(
            RuntimeWarning,
            match=r"archive and result\(\) keep the first value, and a later "
            r"value may remain in the population or the Pareto archive",
        ) as recorded:
            for index, iterator in enumerate(iterators):
                states.append(next(iterator))
                _replace_with_best(shared, COORDINATE_BLOCKS[index], states[-1])
                trace.append(_objective(shared.values))

            while any(live):
                for index, iterator in enumerate(iterators):
                    if not live[index]:
                        continue
                    try:
                        states[index] = next(iterator)
                    except StopIteration as stopped:
                        states[index] = stopped.value
                        live[index] = False
                        continue
                    _replace_with_best(shared, COORDINATE_BLOCKS[index], states[index])
                    trace.append(_objective(shared.values))
        assert 1 <= len(recorded) <= len(runtimes)
    assert all(state.gen > 1 for state in states)
    assert all(state.fe == EVALUATION_BUDGET for state in states)
    assert trace[-1] < trace[0]
    for coordinates in COORDINATE_BLOCKS:
        assert np.any(shared.values[list(coordinates)] != 0.0)

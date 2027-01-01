"""Driven history preserves evaluation metadata and summary behavior."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.invariants import assert_same_publication

from saealib import (
    Problem,
    max_gen,
)
from saealib.algorithm import GA
from saealib.callback import GenerationEndEvent
from saealib.controller import EpsilonSchedule
from saealib.crossover import BLXAlpha
from saealib.evaluator import (
    EvaluationResult,
    Evaluator,
)
from saealib.execution.driving import Optimizer
from saealib.initializer import Random
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem import InequalityConstraint, linear_epsilon_schedule
from saealib.problem.constraint import _feasible_mask
from saealib.strategy import IndividualBased
from saealib.survivor_selection import Truncation


class _MetadataEvaluator(Evaluator):
    def __init__(self, *, noise: bool = True) -> None:
        self.noise_enabled = noise
        self.costs: list[np.ndarray] = []
        self.noises: list[np.ndarray] = []

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        count = len(x)
        cost = np.full(count, len(self.costs) + 1.0)
        self.costs.append(cost.copy())
        noise = np.full((count, problem.n_obj), 0.25) if self.noise_enabled else None
        if noise is not None:
            self.noises.append(noise.copy())
        return EvaluationResult(
            f=np.zeros((count, problem.n_obj)),
            g=np.zeros((count, problem.n_constraints)),
            cost=cost,
            noise=noise,
        )


def _problem(*, constraints: bool = False) -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        constraints=[InequalityConstraint(lambda x: 0.25 - float(x[0]))]
        if constraints
        else [],
    )


def _root(problem: Problem) -> Optimizer:
    algorithm = GA(
        BLXAlpha(0.9, 0.4),
        Uniform(prob=0.1),
        Sequential(),
        Truncation(),
    )
    return Optimizer(
        problem,
        strategy=IndividualBased(0.5, algorithm=algorithm),
        initializer=Random(8, 4),
        termination=max_gen(3),
    )


def _run(
    checked_runtime,
    problem: Problem,
    channels: tuple[str, ...],
    evaluator: Evaluator | None = None,
):
    root = _root(problem)
    with checked_runtime(
        root, seed=17, evaluator=evaluator, history_channels=channels
    ) as runtime:
        runtime.run()
        result = runtime.result()
        history = result.history
    return result, history


def test_evaluation_history_keeps_evaluator_cost_and_noise_rows(
    checked_runtime,
) -> None:
    evaluator = _MetadataEvaluator()
    _result, history = _run(checked_runtime, _problem(), ("evaluation",), evaluator)

    assert history is not None
    costs = np.concatenate(history.blocks("evaluation", "cost"), axis=0)
    noise = np.concatenate(history.blocks("evaluation", "noise"), axis=0)
    np.testing.assert_array_equal(costs[:, 0], np.concatenate(evaluator.costs))
    np.testing.assert_array_equal(noise, np.concatenate(evaluator.noises))


def test_evaluation_history_without_noise_records_nan_rows(
    checked_runtime,
) -> None:
    _result, history = _run(
        checked_runtime, _problem(), ("evaluation",), _MetadataEvaluator(noise=False)
    )

    assert history is not None
    blocks = history.blocks("evaluation", "noise")
    assert blocks
    assert all(np.isnan(block).all() for block in blocks)


def test_summary_feasibility_matches_the_final_population(
    checked_runtime,
) -> None:
    result, history = _run(checked_runtime, _problem(constraints=True), ("summary",))

    assert history is not None
    summary = history.channel("summary")
    cv = result.ctx.population.get_array("cv")
    assert summary["feasible_ratio"][-1] == pytest.approx(np.mean(cv <= 0.0))
    assert summary["min_cv"][-1] == pytest.approx(float(np.min(cv)))


def test_epsilon_summary_reports_strict_feasibility_and_relaxed_diagnostics(
    checked_runtime,
) -> None:
    schedule = linear_epsilon_schedule(eps0=0.5, n_gen=3)
    problem = _problem(constraints=True)
    root = _root(problem)
    snapshots: dict[
        int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]
    ] = {}
    with checked_runtime(root, seed=17, history_channels=("summary",)) as runtime:
        runtime.add_controller(EpsilonSchedule(schedule))

        def record(event: Any) -> None:
            state = event.ctx
            snapshots[int(state.gen)] = (
                state.archive.get_array("f").copy(),
                state.archive.get_array("g").copy(),
                state.population.cv.copy(),
                state.population.get_array("g").copy(),
                state.population.get_array(OBJECTIVE_SOURCE_COLUMN).copy(),
                float(state.comparator.constraint_rule.eps_cv),
            )

        runtime.callbacks.register(GenerationEndEvent, record)
        runtime.run()
        result = runtime.result()

    assert result.history is not None
    summary = result.history.channel("summary")
    assert set(snapshots) == set(summary["gen"][1:])
    relaxed_infeasible = False
    for gen, (
        archive_f,
        archive_g,
        population_cv,
        population_g,
        source,
        epsilon,
    ) in snapshots.items():
        row = int(np.flatnonzero(summary["gen"] == gen)[0])
        feasible = _feasible_mask(problem.constraints, archive_g)
        pool = archive_f[feasible] if feasible.any() else archive_f
        expected_best = float(pool[int(np.argmax(pool @ problem.direction)), 0])
        assert summary["best_f"][row] == pytest.approx(expected_best)
        truly_evaluated = source == 0
        assert summary["feasible_ratio"][row] == pytest.approx(
            float(
                np.mean(
                    _feasible_mask(problem.constraints, population_g[truly_evaluated])
                )
            )
        )
        assert summary["min_cv"][row] == pytest.approx(
            float(np.min(population_cv[truly_evaluated]))
        )
        relaxed_infeasible |= bool(
            np.any(
                (population_g[truly_evaluated, 0] > 0.0)
                & (population_cv[truly_evaluated] <= epsilon)
            )
        )
    assert relaxed_infeasible


def test_history_recording_does_not_change_the_run_trajectory(
    checked_runtime,
) -> None:
    problem = _problem()
    recorded, history = _run(
        checked_runtime, problem, ("summary", "front", "population")
    )
    unrecorded, _ = _run(checked_runtime, problem, ())

    assert_same_publication(recorded.ctx, unrecorded.ctx)
    assert history is not None
    summary = history.channel("summary")
    assert len(summary["gen"]) > 1
    assert np.all(np.isfinite(summary["best_f"]))

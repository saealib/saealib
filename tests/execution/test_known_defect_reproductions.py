"""Minimal reproductions of known component defects through shared run checks."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from _support.component_catalog import (
    CaseConfig,
    build_algorithm,
    build_comparator,
    build_initializer,
    build_strategy,
    make_problem,
)
from _support.values import recorded_problem

from saealib import (
    Optimizer,
    Problem,
    max_steps,
)
from saealib.evaluator import Serial
from saealib.initializer import Initializer


def _base(**kw: Any) -> CaseConfig:
    base = CaseConfig(
        problem="single_min_2d",
        algorithm="ga_blx_uniform",
        strategy="direct",
        surrogate="none",
        acquisition="mean",
        training_set="default",
        planner="all",
        feedback="true",
        comparator="single",
        initializer="random",
        evaluation_path="row",
        context="root",
        change="none",
        seed=1,
    )
    return replace(base, **kw)


class _StoredRows(Initializer):
    def __init__(self, x: np.ndarray, f: np.ndarray | None = None) -> None:
        self.x = np.asarray(x, dtype=float)
        self.f = None if f is None else np.asarray(f, dtype=float)
        self.n_init_archive = self.n_init_population = len(self.x)

    def initial_candidates(self, population: Any, archive: Any, *, limit: Any) -> Any:
        candidates = population.empty_like(capacity=len(self.x))
        candidates.extend({"x": self.x})
        if self.f is not None:
            candidates.update_array("f", self.f.reshape(len(self.x), -1))
        return candidates


def _optimizer(
    case: CaseConfig, problem: Problem, initializer: Any, *, steps: int = 2
) -> Optimizer:
    strategy, _, _, _ = build_strategy(
        case, problem, build_algorithm(case.algorithm, problem)
    )
    return Optimizer(
        problem,
        strategy=strategy,
        initializer=initializer,
        termination=max_steps(steps),
        comparator=build_comparator(case.comparator, problem),
    )


def _root(
    checked_runtime: Any,
    case: CaseConfig,
    *,
    raw: Problem | None = None,
    initializer: Any = None,
) -> None:
    raw = make_problem(case.problem, case.evaluation_path)[0] if raw is None else raw
    wrapped, recorder = recorded_problem(raw)
    if initializer is None:
        initializer = build_initializer(case.initializer)
    options: dict[str, Any] = {
        "seed": case.seed,
        "history_channels": ("summary", "front"),
        "recorder": recorder,
    }
    with checked_runtime(_optimizer(case, wrapped, initializer), **options) as runtime:
        runtime.run()


def test_pso_generation_with_missing_row_updates_swarm(checked_runtime: Any) -> None:
    case = _base(algorithm="pso", initializer="lhs", failing_rows="missing_row")
    raw, _ = make_problem(case.problem, "row")
    objective, calls = raw.func, [0]

    def fail_fourth_call(x: Any) -> float:
        calls[0] += 1
        if calls[0] == 4:
            raise RuntimeError("row exploded")
        return objective(x)

    raw.func = fail_fourth_call
    optimizer = _optimizer(case, raw, build_initializer("lhs"), steps=1)
    with (
        pytest.warns(RuntimeWarning, match="row exploded"),
        checked_runtime(
            optimizer, seed=1, evaluator=Serial(on_failure="skip")
        ) as runtime,
    ):
        initial, moved = list(runtime.iterate())
    assert (len(initial.population), len(moved.archive), calls[0]) == (3, 5, 6)
    arrived = set(moved.archive.candidate_ids) - set(initial.archive.candidate_ids)
    assert arrived <= set(moved.population.candidate_ids)

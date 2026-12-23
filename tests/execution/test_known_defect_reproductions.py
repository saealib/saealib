"""Minimal reproductions of known component defects through shared run checks."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from _support.component_catalog import (
    CaseConfig,
    GuardedInitializer,
    build_algorithm,
    build_comparator,
    build_initializer,
    build_strategy,
    make_problem,
)
from _support.known_defects import (
    PAIR_EXCLUSIONS,
    failure_defect,
    matching_defects,
    matching_exclusions,
)
from _support.values import recorded_problem
from _support.values_recording import TRUE_CODE

from saealib import (
    EvaluationResult,
    Initializer,
    JoblibEvaluator,
    Optimizer,
    Problem,
    SerialEvaluator,
    max_steps,
)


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

    def initial_candidates(
        self, population: Any, archive: Any, *, progress: Any, limit: Any
    ) -> Any:
        candidates = population.empty_like(capacity=len(self.x))
        candidates.extend({"x": self.x})
        if self.f is not None:
            candidates.update_array("f", self.f.reshape(len(self.x), -1))
        return candidates


class _BiasedFidelity(SerialEvaluator):
    """Offset the objective of fidelity 0 and keep the offset rows."""

    def __init__(self) -> None:
        super().__init__()
        self.low: list[tuple[list[float], list[float]]] = []
        self.high: list[Any] = []

    def evaluate_request(self, request: Any, problem: Any) -> Any:
        result = super().evaluate_request(request, problem)
        fidelity = request.metadata.get("fidelity")
        if fidelity == 0:
            x = np.array(request.payload, dtype=float, ndmin=2)
            f = result.f + 5.0 + x[:, 1:2] ** 2
            self.low += zip(x.tolist(), f.tolist(), strict=True)
            return EvaluationResult(f, result.g, candidate_ids=result.candidate_ids)
        self.high += [] if fidelity is None else [fidelity]
        return result


def _expect(config: dict[str, Any], action: Any) -> None:
    entries = (*matching_defects(config), *matching_exclusions(config))
    try:
        action()
    except Exception as error:
        matched = failure_defect(config, error)
        if matched is not None:
            pytest.xfail(f"{matched.name}: {matched.sentence}")
        raise
    if entries:
        pytest.fail(
            f"known defect no longer manifests: {[item.name for item in entries]}"
        )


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
        if case.guard_initial_design and case.problem in {
            "single_min_integer",
            "single_max_categorical",
        }:
            initializer = GuardedInitializer(initializer)
    options: dict[str, Any] = {
        "seed": case.seed,
        "history_channels": ("summary", "front"),
        "recorder": recorder,
    }
    with checked_runtime(_optimizer(case, wrapped, initializer), **options) as runtime:
        runtime.run()


@pytest.mark.parametrize(
    ("initializer", "problem"),
    (
        ("random", "single_min_integer"),
        ("lhs", "single_max_categorical"),
        ("sobol", "single_min_integer"),
        ("genome", "single_max_categorical"),
    ),
)
def test_initial_points_are_repaired_before_evaluation(
    checked_runtime: Any, initializer: str, problem: str
) -> None:
    case = _base(
        problem=problem,
        initializer=initializer,
        guard_initial_design=False,
    )
    _expect(case.as_dict(), lambda: _root(checked_runtime, case))


def test_low_fidelity_rows_are_not_marked_true(checked_runtime: Any) -> None:
    case = _base(planner="promotion", fidelity_evaluator=True)
    problem = make_problem(case.problem, "row")[0]
    evaluator = _BiasedFidelity()
    rows: list[tuple[list[float], list[float]]] = []
    optimizer = _optimizer(case, problem, build_initializer(case.initializer))
    with checked_runtime(optimizer, seed=case.seed, evaluator=evaluator) as runtime:
        runtime.run()
        archive = runtime.optimizer.observation.archive
        true = archive.get_array("objective_source") == TRUE_CODE
        columns = (archive.get_array(name)[true].tolist() for name in ("x", "f"))
        rows += zip(*columns, strict=True)
    assert evaluator.low and evaluator.high

    def action() -> None:
        stored = [row for row in rows if row in evaluator.low]
        assert not stored, f"fidelity 0 value was stored as true: {stored}"

    _expect(case.as_dict(), action)
    assert all(problem.func(np.array(x)) == f[0] for x, f in rows)


def test_stored_rows_without_g_are_not_recorded_feasible(checked_runtime: Any) -> None:
    case = _base(problem="single_min_constrained", stored_rows="without_g")
    raw, _ = make_problem("single_min_constrained", "row")
    x = np.array([[-1.0, 0.0], [0.5, 0.2], [-2.0, -1.0], [0.1, 0.1]])
    _expect(
        case.as_dict(),
        lambda: _root(
            checked_runtime,
            case,
            raw=raw,
            initializer=_StoredRows(x, np.array([float(raw.func(row)) for row in x])),
        ),
    )


def test_stored_rows_outside_bounds_are_repaired(checked_runtime: Any) -> None:
    case = _base(stored_rows="outside_bounds")
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[1.0, 1.0],
        ub=[2.0, 2.0],
    )
    x = np.array([[0.5, 1.5], [-1.0, 0.0], [1.5, 1.5], [2.5, 2.0]])
    _expect(
        case.as_dict(),
        lambda: _root(checked_runtime, case, raw=problem, initializer=_StoredRows(x)),
    )


@pytest.mark.parametrize("exclusion", PAIR_EXCLUSIONS, ids=lambda item: item.name)
def test_pair_exclusion_has_its_recorded_failure(
    checked_runtime: Any, exclusion: Any
) -> None:
    fields: dict[str, Any] = {
        "problem": "single_min_2d",
        "strategy": "gb",
        "surrogate": "gpr",
        "acquisition": "mean",
        "training_set": "default",
        "planner": "all",
        "feedback": "true",
        "comparator": "single",
        "initializer": "random",
    }
    for factor, value in exclusion.pair:
        fields[factor] = value
    if exclusion.name == "generation_based_topk_planner_without_scores":
        fields["problem"] = "single_max_2d"
    if exclusion.name == "pairwise_classifier_all_labels_equal":
        fields.update(strategy="ib", planner="ratio", acquisition="win_rate")
    case = _base(**fields)
    _expect(case.as_dict(), lambda: _root(checked_runtime, case))


def _failing_objective(x: Any) -> float:
    values = np.asarray(x, dtype=float)
    if values[0] > 0.5:
        raise RuntimeError("row exploded")
    return float(np.sum(values**2))


def test_process_joblib_keeps_surviving_rows(checked_runtime: Any) -> None:
    case = _base(initializer="row-fixed", process_joblib=True)
    problem = Problem(
        _failing_objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    initial = _StoredRows(np.array([[-1.0, 0.2], [0.8, -0.3], [0.2, 0.4]]))

    def surviving_rows(evaluator: Any) -> list[list[float]]:
        with (
            pytest.warns(RuntimeWarning, match="row exploded"),
            checked_runtime(
                _optimizer(case, problem, initial, steps=0), seed=1, evaluator=evaluator
            ) as runtime,
        ):
            runtime.run()
            archive = runtime.optimizer.observation.archive
            return sorted(archive.get_array("x").tolist())

    expected = [[-1.0, 0.2], [0.2, 0.4]]
    assert surviving_rows(SerialEvaluator(on_failure="skip")) == expected

    def action() -> None:
        found = surviving_rows(
            JoblibEvaluator(n_jobs=2, backend="loky", on_failure="skip")
        )
        assert found, "process Joblib dropped surviving rows"
        assert found == expected

    _expect(case.as_dict(), action)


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
            optimizer, seed=1, evaluator=SerialEvaluator(on_failure="skip")
        ) as runtime,
    ):
        initial, moved = list(runtime.iterate())
    assert (len(initial.population), len(moved.archive), calls[0]) == (3, 5, 6)

    def action() -> None:
        arrived = set(moved.archive.candidate_ids) - set(initial.archive.candidate_ids)
        assert arrived <= set(moved.population.candidate_ids), (
            "PSO generation with a missing row dropped the rows that arrived"
        )

    _expect(case.as_dict(), action)

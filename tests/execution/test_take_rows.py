"""Taking evaluated rows of an inner observation into the caller's archives."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import Caller, branch_template, run_branch_template
from _support.narrowing import require
from _support.problems import branch_sphere_problem, shifted_maximise_sphere_problem
from _support.runtime_control import drive_to_finish
from _support.strategy_nodes import ScriptedStrategy

from saealib import Problem, RandomInitializer, SerialEvaluator, max_gen
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.driving import (
    Optimizer,
    StepStatus,
)
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    TRUE,
)
from saealib.initializers import Initializer


def _archive_rows(archive: Any) -> tuple[list[int], list[Any], list[Any]]:
    count = len(archive)
    return (
        np.asarray(archive.get_array("id")[:count], dtype=np.int64).tolist(),
        np.asarray(archive.get_array("x")[:count], dtype=float).tolist(),
        np.asarray(archive.get_array("f")[:count], dtype=float).tolist(),
    )


def _take_run(inner: Optimizer, problem: Problem, action: Any, *, generations: int = 1):
    return run_branch_template(
        action, problem, attrs={"inner": inner}, generations=generations, seed=7
    )


def test_take_adds_rows_to_archive_and_pareto_without_changing_population() -> None:
    problem = branch_sphere_problem(2)
    inner = branch_template(1, 2)
    box: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="local")
            runtime = box["runtime"]
            trial = require(runtime.optimization._trial)
            before_archive = _archive_rows(trial.archive)
            before_population = len(trial.population)
            before_charged = runtime.ledger.charged
            result_rows = _archive_rows(result.archive)
            strategy.take(result)
            box["after_archive"] = _archive_rows(trial.archive)
            box["after_pareto"] = _archive_rows(trial.pareto_archive)
            box["population"] = len(trial.population)
            box["charged"] = runtime.ledger.charged
            box["before"] = (
                before_archive,
                before_population,
                before_charged,
                result_rows,
            )

    runtime, _, _, _ = _take_run(inner, problem, action)
    box["runtime"] = runtime
    try:
        drive_to_finish(runtime)
        before_archive, before_pop, before_charged, result_rows = box["before"]
        after_ids, after_x, after_f = box["after_archive"]
        result_ids, result_x, result_f = result_rows
        assert after_ids[: len(before_archive[0])] == before_archive[0]
        assert after_ids[len(before_archive[0]) :] == result_ids
        np.testing.assert_allclose(
            after_x[len(before_archive[0]) :], np.asarray(result_x)
        )
        np.testing.assert_allclose(
            after_f[len(before_archive[0]) :], np.asarray(result_f)
        )
        assert box["population"] == before_pop
        assert box["charged"] == before_charged
        observation = runtime.optimization.observation
        assert len(observation.archive) == len(after_ids)
        assert set(box["after_pareto"][0]) <= set(after_ids)
        best_id = after_ids[int(np.argmin(np.asarray(after_f)[:, 0]))]
        assert best_id in box["after_pareto"][0]
    finally:
        runtime.close()


def test_take_refuses_factory_without_role_and_unbound_component() -> None:
    inner = branch_template(1, 1)
    result: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result.append(strategy.solve(strategy.inner, key="local"))

    runtime, _, caller, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"inner": inner},
        generations=1,
    )
    try:
        runtime.step()
        runtime.step()
        with pytest.raises(ConfigurationError, match="initialize, propose") as info:
            caller.take(result[0])
        assert "strategy" in str(info.value)
    finally:
        runtime.close()
    with pytest.raises(ConfigurationError, match="not bound") as info:
        Caller(lambda strategy, progress: None).take(result[0])
    assert "Caller" in str(info.value)


def test_take_skips_ids_already_in_archive_and_adds_child_rows_once() -> None:
    problem = branch_sphere_problem(2)
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(3),
        problem=problem,
    )
    seen_counts: list[tuple[int, int]] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step in (1, 2):
            strategy.child.step_once()
            child_result = strategy.child.observation
            before = len(require(runtime.optimization._trial).archive)
            strategy.take(child_result)
            after = len(require(runtime.optimization._trial).archive)
            seen_counts.append((before, after))
            strategy.take(child_result)
            assert len(require(runtime.optimization._trial).archive) == after

    runtime, _, _, _ = run_branch_template(
        action,
        problem,
        attrs={"child": child},
        generations=2,
        seed=8,
    )
    try:
        drive_to_finish(runtime)
        observation = runtime.optimization.observation
        ids = _archive_rows(observation.archive)[0]
        assert len(ids) == len(set(ids))
        child_ids = _archive_rows(child.observation.archive)[0]
        assert set(child_ids) <= set(ids)
        assert seen_counts[1][1] > seen_counts[1][0] > 0
    finally:
        runtime.close()


def test_take_keeps_archive_policy_for_same_genome_rows() -> None:
    class FixedInitializer(Initializer):
        def __init__(self, row: list[float]) -> None:
            self.row = row

        def initial_candidates(self, population, archive, *, progress, limit):
            del archive, progress, limit
            candidates = population.empty_like(capacity=1)
            candidates.append({})
            candidates.update_array("x", np.asarray([self.row], dtype=float))
            return candidates

    class FixedStrategy(ScriptedStrategy):
        def _candidates(self, population: Any, attempt: int) -> Any:
            offspring = super()._candidates(population, attempt)
            offspring.update_array("x", np.full((len(offspring), 2), 0.5, dtype=float))
            return offspring

        def apply_results(
            self,
            results,
            population,
            archive,
            *,
            progress,
            comparator=None,
        ) -> None:
            return None

    def shared(x: Any) -> np.ndarray:
        return np.array([float(np.sum((np.asarray(x) - 0.5) ** 2))])

    problem = branch_sphere_problem(2, func=shared)
    inner = Optimizer(
        strategy=FixedStrategy(n=1),
        initializer=FixedInitializer([0.5, 0.5]),
        termination=max_gen(1),
    )
    inner_problem = problem.derive()
    box: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="same", problem=inner_problem)
            before = _archive_rows(require(runtime.optimization._trial).archive)
            strategy.take(result)
            after = _archive_rows(require(runtime.optimization._trial).archive)
            box["rows"] = (before, after, _archive_rows(result.archive))

    caller = Caller(action)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller,
            initializer=FixedInitializer([0.5, 0.5]),
            termination=max_gen(1),
        ),
        problem,
        SerialEvaluator(),
        seed=9,
    )
    box["runtime"] = runtime
    try:
        drive_to_finish(runtime)
        before, after, result_rows = box["rows"]
        assert result_rows[0] == [1]
        assert before[0] == [0]
        assert after[0] == [0]
        assert after[1][0] == before[1][0]
        assert after[2][0] == before[2][0]
    finally:
        runtime.close()


def test_take_refuses_other_run_and_wrong_result_before_change() -> None:
    inner = branch_template(1, 1)
    foreign: list[Any] = []

    def produce(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            foreign.append(strategy.solve(strategy.inner, key="foreign"))

    runtime, _, _, _ = run_branch_template(
        produce,
        branch_sphere_problem(2),
        attrs={"inner": inner},
        generations=1,
        seed=10,
    )
    try:
        drive_to_finish(runtime)
    finally:
        runtime.close()

    errors: list[Exception] = []
    rows_after: list[Any] = []

    def consume(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            trial = require(runtime2.optimization._trial)
            before = _archive_rows(trial.archive)
            for value in (42, foreign[0]):
                try:
                    strategy.take(value)
                except Exception as error:
                    errors.append(error)
            rows_after.append((before, _archive_rows(trial.archive)))

    runtime2, _, _, _ = run_branch_template(
        consume,
        branch_sphere_problem(2),
        attrs={"inner": branch_template(1, 1)},
        generations=1,
        seed=11,
    )
    try:
        drive_to_finish(runtime2)
        assert len(errors) == 2
        assert isinstance(errors[0], ValidationError)
        assert "strategy" in str(errors[0])
        assert "OptimizationState" in str(errors[0])
        assert isinstance(errors[1], ValidationError)
        assert "another run" in str(errors[1])
        assert "strategy" in str(errors[1])
        before, after = rows_after[0]
        assert after == before
    finally:
        runtime2.close()


def test_take_refuses_problem_with_different_evaluation_before_change() -> None:
    outer = branch_sphere_problem(2)
    inner_problem = shifted_maximise_sphere_problem()
    inner = branch_template(1, 1)
    errors: list[ConfigurationError] = []
    rows: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(
                strategy.inner, key="different", problem=inner_problem
            )
            trial = require(runtime.optimization._trial)
            before = (
                _archive_rows(trial.archive),
                _archive_rows(trial.pareto_archive),
            )
            try:
                strategy.take(result)
            except ConfigurationError as error:
                errors.append(error)
            rows.append(
                (
                    before,
                    _archive_rows(trial.archive),
                    _archive_rows(trial.pareto_archive),
                )
            )

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": inner}, generations=1, seed=12
    )
    try:
        drive_to_finish(runtime)
        assert len(errors) == 1
        assert errors[0].code == "take_problem"
        assert "strategy" in str(errors[0])
        before, after, pareto = rows[0]
        assert after == before[0]
        assert pareto == before[1]
    finally:
        runtime.close()


def test_take_accepts_rows_outside_caller_problem_bounds() -> None:
    def shared(x: Any) -> np.ndarray:
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    caller_problem = branch_sphere_problem(
        2, func=shared, lb=[-1.0, -1.0], ub=[1.0, 1.0]
    )
    inner_problem = caller_problem.derive(lb=[-100.0, -100.0], ub=[100.0, 100.0])
    inner = branch_template(1, 2)
    box: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="wide", problem=inner_problem)
            xs = result.archive.get_array("x")[: len(result.archive)]
            assert np.any(np.abs(xs) > 1.0)
            strategy.take(result)
            box["result_rows"] = _archive_rows(result.archive)
            box["after"] = _archive_rows(require(runtime.optimization._trial).archive)

    runtime, _, _, _ = run_branch_template(
        action, caller_problem, attrs={"inner": inner}, generations=1, seed=13
    )
    try:
        with pytest.warns(RuntimeWarning, match="outside the bounds entered"):
            drive_to_finish(runtime)
        result_ids, result_x, _ = box["result_rows"]
        after_ids, after_x, _ = box["after"]
        assert set(result_ids) <= set(after_ids)
        for row, x in zip(result_ids, result_x, strict=True):
            assert after_x[after_ids.index(row)] == pytest.approx(x)
        state = runtime.optimization.observation
        x = np.asarray(state.archive.get_array("x"))
        inside = np.asarray(state.archive.get_array("in_bounds"))
        np.testing.assert_array_equal(inside, np.all(np.abs(x) <= 1.0, axis=1))
        assert not inside.all()
        assert np.all(np.abs(state.pareto_archive.get_array("x")) <= 1.0)
    finally:
        runtime.close()


def _predicted_result(problem: Problem, missing: bool) -> Optimizer:
    class Predicted(ScriptedStrategy):
        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ) -> None:
            super().apply_results(
                results,
                population,
                archive,
                progress=progress,
                comparator=comparator,
            )
            entry: dict[str, Any] = {
                "x": np.asarray([0.25, 0.5]),
                "id": 99,
                "objective_source": np.uint8(
                    OBJECTIVE_SOURCE_CODES["surrogate"]
                    if not missing
                    else OBJECTIVE_SOURCE_CODES[TRUE]
                ),
                "genome": self.problem.space.sample(1, self.rng).take([0]),
            }
            if not missing:
                entry["f"] = np.asarray([1.0])
            archive.add(entry)

    return Optimizer(
        strategy=Predicted(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )


@pytest.mark.parametrize("missing", [False, True])
def test_take_refuses_untrue_or_missing_value_and_takes_nothing(
    missing: bool,
) -> None:
    outer, _ = branch_sphere_problem(2), None
    inner = _predicted_result(outer, missing)
    errors: list[ConfigurationError] = []
    rows: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="predicted", problem=outer)
            trial = require(runtime.optimization._trial)
            before = _archive_rows(trial.archive)
            try:
                strategy.take(result)
            except ConfigurationError as error:
                errors.append(error)
            rows.append((before, _archive_rows(trial.archive)))

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": inner}, generations=1, seed=14
    )
    try:
        drive_to_finish(runtime)
        assert len(errors) == 1
        assert errors[0].code == "take_unevaluated"
        assert "strategy" in str(errors[0])
        assert rows[0][1] == rows[0][0]
    finally:
        runtime.close()


def test_failed_step_take_rolls_back_and_retry_gives_same() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        problem = branch_sphere_problem(2)
        inner = branch_template(1, 2)
        state = {"fail": fail}
        snapshots: list[Any] = []

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                result = strategy.solve(strategy.inner, key="retry")
                strategy.take(result)
                observation = require(runtime.optimization._trial)
                snapshots.append(
                    (
                        _archive_rows(observation.archive),
                        _archive_rows(observation.pareto_archive),
                        len(observation.population),
                    )
                )
                if state["fail"]:
                    state["fail"] = False
                    raise RuntimeError("take retry")

        runtime, _, _, _ = run_branch_template(
            action, problem, attrs={"inner": inner}, generations=1, seed=15
        )
        failures: list[str] = []
        try:
            for _ in range(20):
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
            return (
                _archive_rows(runtime.optimization.observation.archive),
                _archive_rows(runtime.optimization.observation.pareto_archive),
                len(runtime.optimization.observation.population),
                runtime.ledger.charged,
                failures,
            )
        finally:
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert failed[:4] == clean[:4]
    assert failed[4] == ["take retry"]


def test_take_skips_existing_identifier_with_a_different_genome() -> None:
    problem = branch_sphere_problem(2)
    target: dict[str, Any] = {}

    class DuplicateIdStrategy(ScriptedStrategy):
        def __init__(self) -> None:
            super().__init__(n=1)
            self.added = False

        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ) -> None:
            if self.added:
                return
            self.added = True
            parent = target["archive"]
            entry: dict[str, Any] = {}
            for name in parent.schema:
                value = parent.get_array(name)[0]
                entry[name] = value.copy() if isinstance(value, np.ndarray) else value
            x = np.asarray(target["x"], dtype=float)
            entry["x"] = x
            entry["f"] = np.asarray([float(np.sum(x * x))])
            entry["id"] = np.int64(target["id"])
            entry["objective_source"] = np.uint8(OBJECTIVE_SOURCE_CODES[TRUE])
            entry["genome"] = self.problem.space.sample(1, self.rng).take([0])
            archive.add(entry)

    inner = Optimizer(
        strategy=DuplicateIdStrategy(),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    box: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            trial = require(runtime.optimization._trial)
            before = _archive_rows(trial.archive)
            parent_id, parent_x, _ = before
            x = (
                [0.25, 0.5]
                if not np.allclose(parent_x[0], [0.25, 0.5])
                else [0.35, 0.45]
            )
            target.update(archive=trial.archive, id=parent_id[0], x=x)
            result = strategy.solve(strategy.inner, key="duplicate", problem=problem)
            result_ids = _archive_rows(result.archive)[0]
            strategy.take(result)
            box["before"] = before
            box["result_ids"] = result_ids
            box["after"] = _archive_rows(trial.archive)

    runtime, _, _, _ = _take_run(inner, problem, action)
    box["runtime"] = runtime
    try:
        drive_to_finish(runtime)
        before_ids, before_x, before_f = box["before"]
        after_ids, after_x, after_f = box["after"]
        assert before_ids[0] in box["result_ids"]
        assert after_ids.count(before_ids[0]) == 1
        assert after_x[0] == before_x[0]
        assert after_f[0] == before_f[0]
        assert len(after_ids) > len(before_ids)
    finally:
        runtime.close()


def test_take_warns_when_an_inner_row_was_already_archived_with_another_value(
    checked_runtime,
) -> None:
    from _support.strategy_builders import baseline_ga

    from saealib import DirectStrategy, max_fe
    from saealib.execution.driving import Proposal

    calls = [0]

    def objective(x):
        calls[0] += 1
        return np.array([float(x[0]) + (10.0 if calls[0] > 3 else 0.0)])

    problem = Problem(
        objective,
        1,
        1,
        np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )

    class Fixed(Initializer):
        def initial_candidates(self, population, archive, *, progress, limit):
            del archive, progress, limit
            candidates = population.empty_like(capacity=3)
            candidates.extend({"x": np.array([[0.1], [0.2], [0.3]])})
            return candidates

    inner = Optimizer(
        strategy=DirectStrategy(2, algorithm=baseline_ga(problem)),
        initializer=Fixed(),
        termination=max_gen(0),
    )

    class Taker(DirectStrategy):
        def __init__(self, algorithm, template):
            super().__init__(2, algorithm=algorithm)
            self.template = template

        def propose(self, population, archive, *, progress, limit, comparator=None):
            del archive, progress, limit, comparator
            self.take(self.solve(self.template, key=0))
            return Proposal(candidates=population.empty_like(capacity=0), generations=1)

        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ) -> None:
            del results, population, archive, progress, comparator

    optimizer = Optimizer(
        problem,
        strategy=Taker(baseline_ga(problem), inner),
        initializer=Fixed(),
        termination=max_fe(6),
    )
    with (
        pytest.warns(
            RuntimeWarning,
            match=r"archive and result\(\) keep the first value, and a later "
            r"value may remain in the population or the Pareto archive",
        ) as recorded,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert len(recorded) == 1

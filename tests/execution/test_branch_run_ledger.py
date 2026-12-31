"""Inner optimizations evaluated through the run's ledger."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import (
    Caller,
    branch_template,
    counting_branch_problem,
    run_branch_template,
)
from _support.counting import CountingList
from _support.problems import branch_sphere_problem
from _support.runtime_control import drive_to_finish
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy

import saealib.execution._driver as driver_module
from saealib import (
    InequalityConstraint,
    Problem,
    ProblemView,
    RandomInitializer,
    SerialEvaluator,
    max_gen,
)
from saealib.exceptions import ConfigurationError
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.population import Population
from saealib.strategies import OptimizationStrategy


def test_solve_without_evaluator_uses_run_ledger_and_counts_problem() -> None:
    problem, calls = counting_branch_problem()
    inner = branch_template(1, 1)
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(strategy.solve(strategy.inner, key="run"))

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=1, seed=3
    )
    try:
        drive_to_finish(runtime)
        result = results[0]
        assert result.fe > 0
        assert result.finish_reason == "termination"
        assert runtime.ledger.charged_for(problem) >= result.fe
        assert calls["n"] == runtime.ledger.charged_for(problem)
        assert runtime.ledger._problem_records[problem._identity].branch is False
    finally:
        runtime.close()


def test_named_solve_alternative_with_own_view_counts_on_run_ledger() -> None:
    problem, calls = counting_branch_problem()
    inner = branch_template(1, 1)
    results: list[Any] = []
    views: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            views.append(strategy.problem)
            results.append(
                strategy.solve(strategy.inner, key="own-view", problem=strategy.problem)
            )

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=1, seed=3
    )
    try:
        drive_to_finish(runtime)
        result = results[0]
        assert isinstance(views[0], ProblemView)
        assert result.fe > 0
        assert runtime.ledger.charged_for(problem) >= result.fe
        assert calls["n"] == runtime.ledger.charged_for(problem)
    finally:
        runtime.close()


def test_run_problem_budget_and_derived_source_chain_stop_inner() -> None:
    root_problem, root_calls = counting_branch_problem(hard_max_fe=5)
    inner = branch_template(4, 1)
    results: list[Any] = []
    charged: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="local")
            results.append(result)
            charged["root"] = runtime.ledger.charged_for(root_problem)

    runtime, _, _, _ = run_branch_template(
        action, root_problem, attrs={"inner": inner}, generations=1, seed=5
    )
    try:
        drive_to_finish(runtime)
        assert results[0].finish_reason == "hard_max_fe"
        assert runtime.ledger.charged_for(root_problem) == 5
        assert root_calls["n"] == 5
        assert charged["root"] == 5
    finally:
        runtime.close()


def test_derived_and_unrelated_problem_run_on_run_evaluator() -> None:
    root_problem, root_calls = counting_branch_problem()
    derived_holder: dict[str, Problem] = {}
    charged: dict[str, int] = {}
    inner = branch_template(4, 1)
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            derived = root_problem.derive(lb=[0.0, 0.0], ub=[1.0, 1.0], hard_max_fe=3)
            derived_holder["derived"] = derived
            results.append(
                strategy.solve(strategy.inner, key="derived", problem=derived)
            )
            charged["derived"] = runtime.ledger.charged_for(derived)
            charged["root"] = runtime.ledger.charged_for(root_problem)
        if progress.step == 2:
            unrelated, _ = counting_branch_problem(hard_max_fe=4)
            derived_holder["unrelated"] = unrelated
            results.append(
                strategy.solve(strategy.inner, key="unrelated", problem=unrelated)
            )
            charged["unrelated"] = runtime.ledger.charged_for(unrelated)

    runtime, _, _, _ = run_branch_template(
        action, root_problem, attrs={"inner": inner}, generations=2, seed=6
    )
    try:
        drive_to_finish(runtime)
        assert results[0].finish_reason == "hard_max_fe"
        assert charged["derived"] == 3
        assert charged["root"] == 1 + 3
        assert results[1].finish_reason == "hard_max_fe"
        assert charged["unrelated"] == 4
        assert root_calls["n"] == 4
    finally:
        runtime.close()


@pytest.mark.parametrize("common", [None, "pair"])
def test_two_branch_keys_same_genomes_do_not_take_each_others_requests(
    common: Any,
) -> None:
    calls = {"n": 0}

    def func(x: Any) -> np.ndarray:
        calls["n"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    problem = branch_sphere_problem(2, func=func)
    strategy = ScriptedStrategy(n=1)
    strategy.seed = 31
    strategy.generator.seed = 32
    inner = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(1, 1, seed=33),
        termination=max_gen(2),
    )
    snapshots: list[tuple[Any, Any]] = []

    def _snapshot(copy: Any) -> tuple[Any, Any]:
        observation = copy.observation
        return (
            observation.fe,
            (
                observation.archive.get_array("x")[: len(observation.archive)].tolist(),
                observation.archive.get_array("f")[: len(observation.archive)].tolist(),
            ),
        )

    def action(caller: Caller, progress: Any) -> None:
        if progress.step == 1:
            left = caller.branch(
                caller.inner,
                key="left",
                common=common,
                problem=problem,
            )
            right = caller.branch(
                caller.inner,
                key="right",
                common=common,
                problem=problem,
            )
            while left.step_once() is not StepStatus.FINISHED:
                pass
            snapshots.append(_snapshot(left))
            while right.step_once() is not StepStatus.FINISHED:
                pass
            snapshots.append(_snapshot(right))

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1, seed=8
    )
    try:
        drive_to_finish(runtime)
        left_fe, left_rows = snapshots[0]
        right_fe, right_rows = snapshots[1]
        assert left_fe > 0
        assert right_fe == 2 * left_fe
        assert calls["n"] == right_fe
        assert left_rows == right_rows
    finally:
        runtime.close()


def test_two_branches_retry_together_without_cross_adoption() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        calls = {"n": 0}

        def func(x: Any) -> np.ndarray:
            calls["n"] += 1
            return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

        problem = branch_sphere_problem(2, func=func)
        strategy = ScriptedStrategy(n=1)
        strategy.seed = 41
        strategy.generator.seed = 42
        inner = Optimizer(
            strategy=strategy,
            initializer=RandomInitializer(1, 1, seed=43),
            termination=max_gen(2),
        )
        state = {"fail": fail}
        snapshots: list[Any] = []

        def snapshot(copy: Any) -> tuple[Any, ...]:
            observation = copy.observation
            return (
                observation.fe,
                observation.archive.get_array("x")[: len(observation.archive)].tolist(),
                observation.archive.get_array("f")[: len(observation.archive)].tolist(),
            )

        def action(caller: Caller, progress: Any) -> None:
            if progress.step == 1:
                left = caller.branch(
                    caller.inner, key="left", common="pair", problem=problem
                )
                right = caller.branch(
                    caller.inner, key="right", common="pair", problem=problem
                )
                while left.step_once() is not StepStatus.FINISHED:
                    pass
                snapshots.append(snapshot(left))
                while right.step_once() is not StepStatus.FINISHED:
                    pass
                snapshots.append(snapshot(right))
                if state["fail"]:
                    state["fail"] = False
                    raise RuntimeError("both branches retry")

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"inner": inner},
            generations=1,
            seed=23,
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
                snapshots[-2],
                snapshots[-1],
                calls["n"],
                runtime._problem_counts[problem._identity].value,
                failures,
            )
        finally:
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert failed[0] == clean[0]
    assert failed[1] == clean[1]
    assert failed[2] == clean[2]
    assert failed[3] == clean[3]
    assert failed[4] == ["both branches retry"]


def test_retry_after_solve_reuses_run_ledger_requests() -> None:
    def run(fail: bool) -> tuple[Any, int, int, Any]:
        problem, calls = counting_branch_problem()
        inner = branch_template(1, 2)
        results: list[Any] = []
        state = {"fail": fail}

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                results.append(strategy.solve(strategy.inner, key="retry"))
                if state["fail"]:
                    state["fail"] = False
                    raise RuntimeError("outer failed after solve")

        runtime, _, _, _ = run_branch_template(
            action, problem, attrs={"inner": inner}, generations=1, seed=9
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
            result = results[0]
            out = (
                (
                    result.fe,
                    result.finish_reason,
                    result.archive.get_array("x")[: len(result.archive)].tolist(),
                    result.archive.get_array("f")[: len(result.archive)].tolist(),
                ),
                calls["n"],
                runtime.ledger.charged_for(problem),
                failures,
            )
        finally:
            runtime.close()
        return out

    clean = run(False)
    failed = run(True)
    assert clean[3] == []
    assert failed[3] == ["outer failed after solve"]
    assert failed[:3] == clean[:3]


def test_retry_between_inner_steps_reuses_first_step_request() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        problem, calls = counting_branch_problem()
        inner = branch_template(2, 1)
        state = {"fail": fail}
        snapshots: list[Any] = []

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                copied = strategy.branch(strategy.inner, key="between", problem=problem)
                copied.step_once()
                if state["fail"]:
                    state["fail"] = False
                    raise RuntimeError("outer failed between steps")
                while copied.step_once() is not StepStatus.FINISHED:
                    pass
                observation = copied.observation
                snapshots.append(
                    (
                        observation.fe,
                        observation.finish_reason,
                        observation.archive.get_array("x")[
                            : len(observation.archive)
                        ].tolist(),
                        observation.archive.get_array("f")[
                            : len(observation.archive)
                        ].tolist(),
                    )
                )

        runtime, _, _, _ = run_branch_template(
            action, problem, attrs={"inner": inner}, generations=1, seed=10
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
                snapshots[-1],
                calls["n"],
                runtime.ledger.charged_for(problem),
                failures,
            )
        finally:
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert failed[0] == clean[0]
    assert failed[1] == clean[1]
    assert failed[2] == clean[2]
    assert failed[3] == ["outer failed between steps"]


def test_retry_derived_problem_new_object_takes_record_and_count() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        problem, calls = counting_branch_problem()
        inner = branch_template(1, 2)
        state = {"fail": fail}
        results: list[Any] = []
        charged: list[int] = []

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                derived = problem.derive(lb=[0.0, 0.0], ub=[0.75, 0.75], hard_max_fe=4)
                result = strategy.solve(strategy.inner, key="region", problem=derived)
                results.append(result)
                charged.append(runtime.ledger.charged_for(derived))
                if state["fail"]:
                    state["fail"] = False
                    raise RuntimeError("derived retry failed")

        runtime, _, _, _ = run_branch_template(
            action, problem, attrs={"inner": inner}, generations=1, seed=11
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
            result = results[-1]
            return (
                (
                    result.fe,
                    result.finish_reason,
                    result.archive.get_array("x")[: len(result.archive)].tolist(),
                    result.archive.get_array("f")[: len(result.archive)].tolist(),
                ),
                calls["n"],
                runtime.ledger.charged_for(problem),
                charged,
                failures,
            )
        finally:
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert failed[:3] == clean[:3]
    assert failed[4] == ["derived retry failed"]
    assert failed[3][-1] == 4


def test_retry_different_problem_gets_fresh_record_and_no_adoption() -> None:
    def run(fail_value: bool) -> tuple[Any, ...]:
        problem, calls = counting_branch_problem()
        inner = branch_template(1, 1)
        state = {"fail": fail_value}
        results: list[Any] = []

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                budget = 2 if state["fail"] else 3
                derived = problem.derive(
                    lb=[0.0, 0.0], ub=[0.75, 0.75], hard_max_fe=budget
                )
                results.append(
                    strategy.solve(strategy.inner, key="budget", problem=derived)
                )
                if state["fail"]:
                    state["fail"] = False
                    raise RuntimeError("different problem retry")

        runtime, _, _, _ = run_branch_template(
            action, problem, attrs={"inner": inner}, generations=1, seed=12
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
            result = results[-1]
            return (
                (
                    result.fe,
                    result.finish_reason,
                    result.archive.get_array("x")[: len(result.archive)].tolist(),
                ),
                calls["n"],
                failures,
            )
        finally:
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert failed[0] == clean[0]
    assert failed[1] > clean[1]
    assert failed[2] == ["different problem retry"]


def test_problem_records_and_tickets_released_after_each_outer_step() -> None:
    problem, _ = counting_branch_problem()
    inner = branch_template(1, 1)
    results: list[Any] = []
    snapshots: list[tuple[int, int, int, int, int]] = []

    def action(strategy: Caller, progress: Any) -> None:
        if 1 <= progress.step <= 3:
            derived = problem.derive(lb=[0.0, 0.0], ub=[1.0, 1.0], hard_max_fe=2)
            results.append(
                strategy.solve(
                    strategy.inner, key=f"region-{progress.step}", problem=derived
                )
            )

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=3, seed=13
    )
    try:
        runtime.step()
        for _ in range(3):
            runtime.step()
            snapshots.append(
                (
                    len(runtime.ledger._problem_records),
                    len(runtime.ledger._records),
                    len(runtime.ledger._tickets),
                    len(runtime.ledger._log),
                    len(runtime.ledger._plan_serials),
                )
            )
        assert len(results) == 3
        assert all(item[0] == 1 for item in snapshots)
        assert all(item[1] == 0 for item in snapshots)
        assert all(item[2] == 0 for item in snapshots)
        assert all(item[3] == 0 for item in snapshots)
        assert all(item[4] == 0 for item in snapshots)
    finally:
        runtime.close()


def test_reused_run_ledger_problem_keeps_its_count_across_steps() -> None:
    problem, _ = counting_branch_problem()
    shared = problem.derive(hard_max_fe=6)
    inner = branch_template(3, 1)
    results: list[Any] = []
    charged: list[int] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step in (1, 2):
            results.append(
                strategy.solve(
                    strategy.inner,
                    key=f"reuse-{progress.step}",
                    problem=shared,
                )
            )
            charged.append(runtime._problem_counts[shared._identity].value)

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=2, seed=14
    )
    try:
        drive_to_finish(runtime)
        assert len(results) == 2
        assert charged[-1] == 6
        assert charged[1] >= charged[0]
        assert results[1].finish_reason == "hard_max_fe"
    finally:
        runtime.close()


def test_a_problem_held_in_a_container_subclass_keeps_its_budget_across_copies() -> (
    None
):
    class Holder(OptimizationStrategy):
        requires_surrogate = False
        held: OrderedDict[str, Problem]

        def __init__(self, child: Optimizer) -> None:
            self.child = child

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            self.solve(self.child, key="inner", problem=self.held["held"])
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            pass
            return population

    shared, calls = counting_branch_problem(hard_max_fe=4)
    holder = Holder(branch_template(4, 1))
    setattr(holder, "held", OrderedDict([("held", shared)]))
    template = Optimizer(
        strategy=holder,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step in (1, 2):
            results.append(strategy.solve(template, key=f"step-{progress.step}"))

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"template": template},
        generations=2,
        seed=16,
    )
    try:
        drive_to_finish(runtime)
        assert len(results) == 2
        assert calls["n"] == 4
    finally:
        runtime.close()


def test_run_ledger_branch_refuses_problem_counted_by_given_evaluator() -> None:
    calls = {"n": 0}

    def func(x: Any) -> np.ndarray:
        calls["n"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    given_problem = branch_sphere_problem(2, func=func)
    inner = branch_template(1, 1)
    errors: list[ConfigurationError] = []
    after_given: list[int] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                strategy.inner,
                key="given",
                problem=given_problem,
                evaluator=SerialEvaluator(),
            )
            after_given.append(calls["n"])
        if progress.step == 2:
            try:
                strategy.solve(
                    strategy.inner,
                    key="run",
                    problem=given_problem,
                )
            except ConfigurationError as error:
                errors.append(error)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=2, seed=15
    )
    try:
        drive_to_finish(runtime)
        assert errors
        assert errors[0].code == "branch_problem"
        assert "given evaluator" in str(errors[0])
        assert calls["n"] == after_given[0]
    finally:
        runtime.close()


def test_async_evaluator_waits_for_branch_run_requests() -> None:
    from saealib.evaluators import AsyncEvaluator

    problem, calls = counting_branch_problem()
    inner = branch_template(1, 1)
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(strategy.solve(strategy.inner, key="async"))

    evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=2)
    caller = Caller(action)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(1)
        ),
        problem,
        evaluator,
        seed=16,
    )
    try:
        drive_to_finish(runtime)
        assert results and results[0].fe > 0
        assert calls["n"] == runtime.ledger.charged_for(problem)
    finally:
        runtime.close()
        evaluator.close()


def test_scripted_out_of_order_arrivals_wait_for_branch() -> None:
    problem, calls = counting_branch_problem()
    inner = branch_template(1, 2)
    evaluator = ScriptedEvaluator()
    evaluator.delays[2] = 2
    evaluator.delays[1] = 0
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(strategy.solve(strategy.inner, key="scripted"))

    caller = Caller(action)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(1)
        ),
        problem,
        evaluator,
        seed=17,
    )
    try:
        drive_to_finish(runtime)
        assert results and results[0].fe > 0
        assert calls["n"] == runtime.ledger.charged_for(problem)
        assert len(evaluator.submitted) >= 1
    finally:
        runtime.close()


class _FixedProbeStrategy(ScriptedStrategy):
    def _candidates(self, population: Any, attempt: int) -> Any:
        offspring = super()._candidates(population, attempt)
        values = np.tile(np.array([[0.25, 0.5]], dtype=float), (len(offspring), 1))
        offspring.update_array("x", values)
        return offspring

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        comparator: Any = None,
    ) -> Population:
        return population


def test_long_inner_search_work_does_not_grow_with_steps() -> None:
    inner = Optimizer(
        strategy=_FixedProbeStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(400),
    )
    problem, _ = counting_branch_problem()
    visits: list[int] = []
    holder: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            records = CountingList(runtime.ledger._records)
            runtime.ledger._records = records
            copied = strategy.branch(strategy.inner, key="long", problem=problem)
            while True:
                before = records.reads
                status = copied.step_once()
                visits.append(records.reads - before)
                if status is StepStatus.FINISHED:
                    break
            holder["observation"] = copied.observation
            holder["records"] = len(records)
            holder["lens"] = (
                len(copied.observation.archive),
                len(copied.observation.population),
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1, seed=18
    )
    try:
        runtime.step()
        runtime.step()
        assert len(visits) == 402
        assert holder["lens"][0] <= 2
        assert holder["lens"][1] <= 1
        assert sum(visits[-50:]) <= 4 * sum(visits[:50])
    finally:
        runtime.close()


class _BranchReleasingEvaluator(ScriptedEvaluator):
    def __init__(self) -> None:
        super().__init__()
        self.root_id: int | None = None

    def submit(self, request: Any, problem: Any) -> Any:
        request_id = int(request.request_id)
        if request_id == 2:
            self.root_id = request_id
            self.delays[request_id] = 10
        elif request_id > 2 and self.root_id is not None:
            self.delays[self.root_id] = 0
        return super().submit(request, problem)


class _RefillingBranching(ScriptedStrategy):
    supports_async_refill = True

    def __init__(self, inner: Optimizer, holder: dict[str, Any]) -> None:
        super().__init__(n=1)
        self.inner = inner
        self.holder = holder
        self.results: list[Any] = []
        self.log_after_branch: list[list[tuple[int, bool]]] = []

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        if self.progress.step == 2:
            self.results.append(self.solve(self.inner, key="branch"))
            self.log_after_branch.append(
                [
                    (int(arrival.request_id), bool(arrival.final))
                    for arrival in self.holder["runtime"].ledger.rewind()
                ]
            )
        return super().propose(
            population,
            archive,
            limit=limit,
            comparator=comparator,
        )

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def test_branch_wait_keeps_caller_pending_arrival_for_caller() -> None:
    problem, calls = counting_branch_problem()
    inner = branch_template(2, 1)
    evaluator = _BranchReleasingEvaluator()
    holder: dict[str, Any] = {}
    strategy = _RefillingBranching(inner, holder)
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(1, 1), termination=max_gen(3)
    )
    runtime = _runtime_configured(root, problem, evaluator, seed=19, max_pending=2)
    holder["runtime"] = runtime
    try:
        statuses = []
        for _ in range(30):
            status = runtime.step()
            statuses.append(status)
            if status is StepStatus.FINISHED:
                break
        assert statuses[-1] is StepStatus.FINISHED
        assert (2, True) in strategy.log_after_branch[0]
        root_request = evaluator.submitted[1]
        root_ids = np.asarray(root_request.candidate_ids, dtype=np.int64)
        archived = runtime.optimization.published.archive
        archive_ids = set(
            np.asarray(
                archived.get_array("id")[: len(archived)], dtype=np.int64
            ).tolist()
        )
        assert all(int(value) in archive_ids for value in root_ids)
        assert strategy.results[0].fe > 0
        assert calls["n"] == runtime.ledger.charged_for(problem)
    finally:
        runtime.close()


def test_close_during_branch_wait_closes_run() -> None:
    problem, _ = counting_branch_problem()
    evaluator = ScriptedEvaluator()
    evaluator.delays[2] = 5
    inner = branch_template(1, 1)
    holder: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(strategy.inner, key="wait")

    caller = Caller(action)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(1)
        ),
        problem,
        evaluator,
        seed=20,
    )
    holder["runtime"] = runtime
    original = driver_module.time.sleep
    closed = {"done": False}

    def close(_: Any, /) -> None:
        if not closed["done"]:
            closed["done"] = True
            runtime.close()

    setattr(driver_module.time, "sleep", close)
    try:
        runtime.step()
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        assert info.value.code == "runtime_closed"
        assert runtime.closed
    finally:
        driver_module.time.sleep = original
        runtime.close()


@pytest.mark.parametrize("interrupt", [False, True])
def test_retry_during_branch_wait_equals_uninterrupted(interrupt: bool) -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        problem, calls = counting_branch_problem()
        evaluator = ScriptedEvaluator()
        evaluator.delays[2] = 3
        inner = branch_template(1, 1)
        results: list[Any] = []
        armed = {"fail": fail}

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                results.append(strategy.solve(strategy.inner, key="wait"))

        caller = Caller(action)
        caller.inner = inner
        runtime = _runtime_configured(
            Optimizer(
                strategy=caller,
                initializer=RandomInitializer(1, 1),
                termination=max_gen(1),
            ),
            problem,
            evaluator,
            seed=21,
        )
        original = driver_module.time.sleep

        def stop_wait(seconds: Any, /) -> None:
            if armed["fail"]:
                armed["fail"] = False
                if interrupt:
                    raise KeyboardInterrupt("wait interrupted")
                raise RuntimeError("wait failed")
            original(seconds)

        setattr(driver_module.time, "sleep", stop_wait)
        failures: list[str] = []
        try:
            for _ in range(20):
                try:
                    status = runtime.step()
                except KeyboardInterrupt as error:
                    failures.append(str(error))
                    driver_module.time.sleep = original
                    continue
                except RuntimeError as error:
                    failures.append(str(error))
                    driver_module.time.sleep = original
                    continue
                if status is StepStatus.FINISHED:
                    break
            result = results[0]
            return (
                (
                    result.fe,
                    result.finish_reason,
                    result.archive.get_array("x")[: len(result.archive)].tolist(),
                ),
                calls["n"],
                len(evaluator.submitted),
                failures,
            )
        finally:
            driver_module.time.sleep = original
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert failed[0] == clean[0]
    assert failed[1] == clean[1]
    assert failed[2] == clean[2]
    assert failed[3] == ["wait interrupted" if interrupt else "wait failed"]


def test_nested_run_ledger_branch_retries_equal_and_releases_problems() -> None:
    nested_calls: list[Any] = []

    class Nesting(OptimizationStrategy):
        requires_surrogate = False

        def __init__(self, inner: Optimizer) -> None:
            self.inner = inner

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            if self.progress.step == 1:
                nested_calls.append(self.solve(self.inner, key="nested"))
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            pass
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    def run(fail: bool) -> tuple[Any, ...]:
        nested_calls.clear()
        problem, calls = counting_branch_problem()
        inner = branch_template(1, 1)
        outer = Optimizer(
            strategy=Nesting(inner),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
        )
        state = {"fail": fail}
        results: list[Any] = []

        def action(caller: Caller, progress: Any) -> None:
            if progress.step == 1:
                derived = problem.derive(lb=[0.0, 0.0], ub=[1.0, 1.0])
                results.append(caller.solve(caller.outer, key="outer", problem=derived))
                if state["fail"]:
                    state["fail"] = False
                    raise RuntimeError("nested outer failure")

        caller = Caller(action)
        caller.outer = outer
        runtime = _runtime_configured(
            Optimizer(
                strategy=caller,
                initializer=RandomInitializer(1, 1),
                termination=max_gen(1),
            ),
            problem,
            SerialEvaluator(),
            seed=22,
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
            result = results[-1]
            return (
                (
                    result.fe,
                    result.finish_reason,
                    result.archive.get_array("x")[: len(result.archive)].tolist(),
                ),
                len(nested_calls),
                len(runtime.ledger._problem_records),
                len(runtime.ledger._records),
                len(runtime.ledger._tickets),
                calls["n"],
                failures,
            )
        finally:
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert failed[0] == clean[0]
    assert clean[1] == 1
    assert failed[1] == 2
    assert failed[5] == clean[5]
    assert clean[2] == 1
    assert clean[3] == clean[4] == 0
    assert failed[6] == ["nested outer failure"]


def test_retry_with_different_constraints_evaluates_the_new_problem() -> None:
    constraint = InequalityConstraint(lambda x: float(np.asarray(x)[0]) - 0.2)

    def run(fail: bool) -> tuple[Any, ...]:
        root_problem, root_calls = counting_branch_problem()
        inner = branch_template(2, 1)
        state = {"fail": fail}
        box: dict[str, Any] = {}

        def action(caller: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            if state["fail"]:
                constraints: list[Any] = []
            else:
                constraints = [constraint]
            problem = Problem(
                func=root_problem.func,
                dim=2,
                n_obj=1,
                direction=root_problem.direction,
                lb=root_problem.lb,
                ub=root_problem.ub,
                constraints=constraints,
                source=root_problem,
                hard_max_fe=3,
            )
            result = caller.solve(caller.tmpl, key="region", problem=problem)
            box["result"] = (
                result.fe,
                result.finish_reason,
                result.archive.get_array("x")[: len(result.archive)].tolist(),
                result.archive.get_array("f")[: len(result.archive)].tolist(),
                result.archive.get_array("g")[: len(result.archive)].tolist(),
                result.archive.get_array("cv")[: len(result.archive)].tolist(),
            )
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("constraints retry")

        runtime, _, _, _ = run_branch_template(
            action,
            root_problem,
            attrs={"tmpl": inner},
            generations=1,
            seed=24,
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
            return box["result"], root_calls["n"], failures
        finally:
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert failed[0] == clean[0]
    assert failed[2] == ["constraints retry"]
    assert failed[1] > clean[1]
    assert np.asarray(failed[0][4]).shape[1:] == (1,)


def test_retry_with_another_persistent_problem_uses_one_count() -> None:
    root_problem, _ = counting_branch_problem()
    calls = {"n": 0}

    def objective(x: Any) -> np.ndarray:
        calls["n"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    persistent = Problem(
        func=objective,
        dim=2,
        n_obj=1,
        direction=root_problem.direction,
        lb=root_problem.lb,
        ub=root_problem.ub,
        hard_max_fe=10,
    )
    inner = branch_template(2, 1)
    state = {"phase": 0}
    box: dict[str, Any] = {}

    def action(caller: Caller, progress: Any) -> None:
        if progress.step == 1:
            caller.solve(caller.tmpl, key="first", problem=persistent)
            box["first"] = runtime._problem_counts[persistent._identity].value
        if progress.step == 2:
            if state["phase"] == 0:
                state["phase"] = 1
                other = Problem(
                    func=objective,
                    dim=2,
                    n_obj=1,
                    direction=root_problem.direction,
                    lb=root_problem.lb,
                    ub=root_problem.ub,
                    hard_max_fe=10,
                )
                caller.solve(caller.tmpl, key="second", problem=other)
                raise RuntimeError("another persistent problem")
            caller.solve(caller.tmpl, key="second", problem=persistent)
            record = runtime.ledger._problem_records[persistent._identity]
            box["shared"] = (
                record.count is runtime._problem_counts[persistent._identity]
            )
            box["key"] = record.key
            box["last"] = runtime._problem_counts[persistent._identity].value

    runtime, _, _, _ = run_branch_template(
        action,
        root_problem,
        attrs={"tmpl": inner},
        generations=2,
        seed=25,
    )
    failures: list[str] = []
    try:
        for _ in range(30):
            try:
                status = runtime.step()
            except RuntimeError as error:
                failures.append(str(error))
                continue
            if status is StepStatus.FINISHED:
                break
    finally:
        runtime.close()
    assert failures == ["another persistent problem"]
    assert box["shared"] is True
    assert box["key"][1] != 0
    assert box["last"] >= box["first"]


def test_receive_on_branch_retries_with_failed_outer_step() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        problem, calls = counting_branch_problem()
        inner = branch_template(2, 2)
        state = {"fail": fail}
        snapshots: list[Any] = []

        def action(caller: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            copied = caller.branch(caller.inner, key="recv", problem=problem)
            copied.step_once()
            copied.receive([1.5, 2.5], target="population")
            while copied.step_once() is not StepStatus.FINISHED:
                pass
            observation = copied.observation
            archive = observation.archive
            population = observation.population
            snapshots.append(
                (
                    observation.fe,
                    observation.finish_reason,
                    archive.get_array("x")[: len(archive)].tolist(),
                    archive.get_array("f")[: len(archive)].tolist(),
                    population.get_array("x")[: len(population)].tolist(),
                    population.get_array("f")[: len(population)].tolist(),
                )
            )
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("receive retry")

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"inner": inner},
            generations=1,
            seed=26,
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
                snapshots[-1],
                calls["n"],
                runtime._problem_counts[problem._identity].value,
                failures,
            )
        finally:
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert failed[0] == clean[0]
    assert failed[1] == clean[1]
    assert failed[2] == clean[2]
    assert failed[3] == ["receive retry"]
    assert any(row == [1.5, 2.5] for row in failed[0][2])
    assert any(row == [1.5, 2.5] for row in failed[0][4])


def _branch_rows(result: Any) -> tuple[Any, ...]:
    count = len(result.archive)
    return (
        result.fe,
        result.finish_reason,
        np.asarray(result.archive.get_array("id")[:count], dtype=np.int64).tolist(),
        np.asarray(result.archive.get_array("x")[:count], dtype=float)
        .round(9)
        .tolist(),
        np.asarray(result.archive.get_array("f")[:count], dtype=float)
        .round(9)
        .tolist(),
    )


@pytest.mark.parametrize("budget", [10, 5])
def test_branch_retry_reordering_keeps_each_problem_record(budget: int) -> None:
    def run(fail: bool) -> tuple[dict[str, tuple[Any, ...]], list[str]]:
        root_problem, _ = counting_branch_problem()
        inner = branch_template(1, 2)
        box: dict[str, Any] = {"attempt": 0}
        failures: list[str] = []

        def action(caller: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            attempt = box["attempt"]
            box["attempt"] += 1
            left_problem = root_problem.derive(
                lb=[0.0, 0.0], ub=[1.0, 1.0], hard_max_fe=budget
            )
            right_problem = root_problem.derive(
                lb=[-1.0, -1.0], ub=[0.0, 0.0], hard_max_fe=budget
            )
            if not fail or attempt == 1:
                order = (("right", right_problem), ("left", left_problem))
            else:
                order = (("left", left_problem),)
            for key, problem in order:
                box[key] = _branch_rows(
                    caller.solve(caller.inner, key=key, problem=problem)
                )
                if fail and attempt == 0:
                    raise RuntimeError("branch order retry")

        runtime, _, _, _ = run_branch_template(
            action,
            root_problem,
            attrs={"inner": inner},
            generations=1,
            seed=4,
        )
        try:
            for _ in range(10):
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
        finally:
            runtime.close()
        return {key: box[key] for key in ("left", "right")}, failures

    clean, clean_failures = run(False)
    failed, failed_failures = run(True)
    assert clean_failures == []
    assert failed_failures == ["branch order retry"]
    assert failed["right"] == clean["right"]
    if budget == 10:
        assert failed["left"] == clean["left"]
    else:
        assert failed["left"][3:] == ([], [])


def test_branch_retry_with_run_problem_keeps_each_branch_values() -> None:
    def run(fail: bool) -> tuple[dict[str, list[Any]], list[str]]:
        root_problem, _ = counting_branch_problem()
        inner = branch_template(1, 2)
        box: dict[str, Any] = {"attempt": 0}
        failures: list[str] = []

        def action(caller: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            attempt = box["attempt"]
            box["attempt"] += 1
            order = ("right", "left") if not fail or attempt == 1 else ("left",)
            for key in order:
                result = caller.solve(caller.inner, key=key, problem=root_problem)
                count = len(result.archive)
                box[key] = [
                    np.asarray(result.archive.get_array("x")[:count], dtype=float)
                    .round(9)
                    .tolist(),
                    np.asarray(result.archive.get_array("f")[:count], dtype=float)
                    .round(9)
                    .tolist(),
                ]
                if fail and attempt == 0:
                    raise RuntimeError("run problem retry")

        runtime, _, _, _ = run_branch_template(
            action,
            root_problem,
            attrs={"inner": inner},
            generations=1,
            seed=6,
        )
        try:
            for _ in range(10):
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
        finally:
            runtime.close()
        return {"left": box["left"], "right": box["right"]}, failures

    clean, clean_failures = run(False)
    failed, failed_failures = run(True)
    assert clean_failures == []
    assert failed_failures == ["run problem retry"]
    assert failed["right"] == clean["right"]
    assert failed["left"] == clean["left"]
    assert clean["left"] != clean["right"]


def test_nested_branches_with_equal_inner_keys_keep_outer_keys() -> None:
    def run(fail: bool) -> tuple[dict[str, tuple[Any, ...]], list[str]]:
        root_problem, _ = counting_branch_problem()
        inner = branch_template(1, 1)

        class Nesting(OptimizationStrategy):
            requires_surrogate = False

            def __init__(self, nested: Optimizer) -> None:
                self.nested = nested

            def propose(
                self, population, archive, *, limit, comparator=None
            ) -> Proposal:
                if self.progress.step == 1:
                    region = self.problem.derive(
                        lb=[-1.0, -1.0], ub=[1.0, 1.0], hard_max_fe=2
                    )
                    self.take(self.solve(self.nested, key="same", problem=region))
                return Proposal(candidates=population.empty_like())

            def apply_results(
                self, results, population, archive, *, comparator=None
            ) -> Population:
                pass
                return population

            reads = (
                "progress.step",
                "progress.fe",
                "progress.gen",
                "progress.decision_count",
            )

        outer = Optimizer(
            strategy=Nesting(inner),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
        )
        box: dict[str, Any] = {"attempt": 0}
        failures: list[str] = []

        def action(caller: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            attempt = box["attempt"]
            box["attempt"] += 1
            order = ("right", "left") if not fail or attempt == 1 else ("left",)
            for key in order:
                result = caller.solve(caller.outer, key=key, problem=root_problem)
                box[key] = _branch_rows(result)
                if fail and attempt == 0:
                    raise RuntimeError("nested order retry")

        runtime, _, _, _ = run_branch_template(
            action,
            root_problem,
            attrs={"outer": outer},
            generations=1,
            seed=9,
        )
        try:
            for _ in range(10):
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
        finally:
            runtime.close()
        return {key: box[key] for key in ("left", "right")}, failures

    clean, clean_failures = run(False)
    failed, failed_failures = run(True)
    assert clean_failures == []
    assert failed_failures == ["nested order retry"]
    assert failed["right"] == clean["right"]
    assert len(clean["right"][2]) > 1
    assert len(clean["left"][2]) > 1
    assert len(failed["left"][2]) == 1
    assert failed["left"][3][0] == clean["left"][3][0]
    assert failed["left"][4][0] == clean["left"][4][0]


def test_given_and_run_problem_conflicts_do_not_depend_on_branch_order() -> None:
    def func(x: Any) -> np.ndarray:
        return np.array([float(np.sum((np.asarray(x, dtype=float) - 0.3) ** 2))])

    def execute(
        order: tuple[str, str],
        given_problem: Problem,
        run_problem: Problem,
    ) -> list[tuple[str, str | None]]:
        inner = branch_template(1, 1)
        errors: list[tuple[str, str | None]] = []

        def action(caller: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            for kind in order:
                try:
                    if kind == "given":
                        caller.solve(
                            caller.inner,
                            key="given",
                            problem=given_problem,
                            evaluator=SerialEvaluator(),
                        )
                    else:
                        caller.solve(
                            caller.inner,
                            key="run",
                            problem=run_problem,
                        )
                except ConfigurationError as error:
                    errors.append((kind, error.code))

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"inner": inner},
            generations=1,
            seed=12,
        )
        try:
            drive_to_finish(runtime)
        finally:
            runtime.close()
        return errors

    orders = (("given", "run"), ("run", "given"))
    for order in orders:
        separate_given = branch_sphere_problem(2, func=func)
        separate_run = branch_sphere_problem(2, func=func)
        assert execute(order, separate_given, separate_run) == []

        same = branch_sphere_problem(2, func=func)
        assert execute(order, same, same) == [(order[1], "branch_problem")]

        source = branch_sphere_problem(2, func=func)
        source_given = source.derive(lb=[0.0, 0.0], ub=[1.0, 1.0])
        source_run = source.derive(lb=[0.0, 0.0], ub=[1.0, 1.0])
        assert execute(order, source_given, source_run) == [
            (order[1], "branch_problem")
        ]


@pytest.mark.parametrize("failed_trial_results", ["reproducible", "budget"])
def test_a_branch_template_with_refill_does_not_refill_with_a_pending_limit(
    failed_trial_results: str,
) -> None:
    class Refilling(ScriptedStrategy):
        supports_async_refill = True

    problem, _ = counting_branch_problem()
    inner = Optimizer(
        strategy=Refilling(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    results: list[Any] = []

    def action(caller: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(caller.solve(caller.inner, key="inner"))

    caller = Caller(action)
    caller.inner = inner
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(2)
    )
    runtime = _runtime_configured(
        root,
        problem,
        SerialEvaluator(),
        seed=13,
        max_pending=2,
        failed_trial_results=failed_trial_results,
    )
    try:
        statuses = drive_to_finish(runtime)
        assert statuses[-1] is StepStatus.FINISHED
        assert len(results) == 1
        assert results[0].finish_reason == "termination"
        assert results[0].fe > 0
        assert runtime.optimization.refill is False
    finally:
        runtime.close()

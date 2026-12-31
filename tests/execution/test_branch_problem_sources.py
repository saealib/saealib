"""Problem sources and enclosing checks of inner optimizations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import Caller, branch_template, run_branch_template
from _support.component_doubles import SHARED_DEFAULT, _DefaultMode
from _support.ledger_helpers import CandidateRows, ledger_owner
from _support.problems import branch_sphere_problem
from _support.runtime_control import drive_to_finish
from _support.strategy_nodes import ScriptedStrategy

from saealib import (
    EvaluateAll,
    Problem,
    RandomInitializer,
    SerialEvaluator,
    max_fe,
    max_gen,
)
from saealib.component import Component
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._ledger import (
    EvaluationPlan,
    _EvaluationLedger,
)
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.population import Population, PopulationAttribute
from saealib.strategies import OptimizationStrategy


def _problem_with_func(func: Any, **kwargs: Any) -> Problem:
    return branch_sphere_problem(2, func=func, **kwargs)


class _ModeHolder(Component):
    def __init__(self, marker: Any = _DefaultMode.DEFAULT) -> None:
        self.marker = marker
        self.is_default = marker is _DefaultMode.DEFAULT


class _ReduceHolder(Component):
    def __init__(self, marker: Any = SHARED_DEFAULT) -> None:
        self.marker = marker
        self.is_default = marker is SHARED_DEFAULT


class _Recorder:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, x: Any) -> np.ndarray:
        self.calls += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])


def test_copy_of_unrelated_problem_with_caller_function_is_refused_before_eval() -> (
    None
):
    score = _Recorder()
    outer = _problem_with_func(score)
    inner = branch_template(1, 1)
    seen: list[ConfigurationError] = []
    before: list[int] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        before.append(score.calls)
        decoy = _problem_with_func(lambda x: np.array([0.0]))
        for name, problem in (
            ("plain", _problem_with_func(score)),
            ("decoy", _problem_with_func(score, source=decoy)),
        ):
            with pytest.raises(ConfigurationError) as info:
                strategy.solve(
                    strategy.inner,
                    key=name,
                    problem=problem,
                    evaluator=SerialEvaluator(),
                )
            seen.append(info.value)
        before.append(score.calls)

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": inner}, generations=1, seed=3
    )
    try:
        runtime.step()
        runtime.step()
        assert [error.code for error in seen] == [
            "unrelated_problem_shares_function",
            "unrelated_problem_shares_function",
        ]
        assert before[0] == before[1]
    finally:
        runtime.close()


class _HeldProblemStrategy(OptimizationStrategy):
    requires_surrogate = False

    def __init__(self, child: Optimizer, problem: Problem, payload: list[str]) -> None:
        self.child = child
        self.held_problem = problem
        self.payload = payload

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        self.solve(self.child, key="inner", problem=self.held_problem)
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        pass
        return population


def test_copy_shares_strategy_held_problem_and_source_and_copies_other_objects() -> (
    None
):
    source = branch_sphere_problem(2)
    held = source.derive()
    payload = ["template"]
    template = Optimizer(
        strategy=_HeldProblemStrategy(branch_template(1, 1), held, payload),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copied = strategy.branch(strategy.template, key="copy")
            seen["problem"] = copied.strategy.held_problem
            seen["source"] = copied.strategy.held_problem.source
            seen["payload"] = copied.strategy.payload

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"template": template},
        generations=1,
        seed=11,
    )
    try:
        drive_to_finish(runtime)
        assert seen["problem"] is held
        assert seen["source"] is source
        assert seen["payload"] == payload
        assert seen["payload"] is not payload
    finally:
        runtime.close()


def test_solve_caps_problem_held_by_strategy_in_nested_branch() -> None:
    calls = {"n": 0}

    def func(x: Any) -> np.ndarray:
        calls["n"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    source = branch_sphere_problem(2, func=func, hard_max_fe=4)
    held = source.derive()
    template = Optimizer(
        strategy=_HeldProblemStrategy(branch_template(2, 4), held, []),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(3),
    )
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step in (1, 2):
            results.append(
                strategy.solve(strategy.template, key=f"step-{progress.step}")
            )

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"template": template},
        generations=3,
        seed=12,
    )
    try:
        drive_to_finish(runtime)
        assert len(results) == 2
        assert calls["n"] == 4
    finally:
        runtime.close()


def test_copy_sharing_caller_problem_with_max_fe_is_refused_before_eval() -> None:
    score = _Recorder()
    outer = _problem_with_func(score)
    inner = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=max_fe(10),
    )
    seen: list[ConfigurationError] = []
    before: list[int] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        before.append(score.calls)
        with pytest.raises(ConfigurationError) as info:
            strategy.solve(strategy.inner, key="shared")
        seen.append(info.value)
        before.append(score.calls)

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": inner}, generations=1, seed=4
    )
    try:
        runtime.step()
        runtime.step()
        assert seen[0].code == "shared_problem_with_max_fe"
        assert before[0] == before[1]
    finally:
        runtime.close()


@pytest.mark.parametrize("mode", ["shared", "derived"])
def test_local_search_guidance_works_from_a_component(mode: str) -> None:
    score = _Recorder()
    outer = _problem_with_func(score)
    termination = max_gen(1) if mode == "shared" else max_fe(8)
    inner = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=termination,
    )
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        problem = strategy.problem if mode == "shared" else strategy.problem.derive()
        results.append(strategy.solve(strategy.inner, key=mode, problem=problem))

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": inner}, generations=1, seed=4
    )
    try:
        runtime.step()
        runtime.step()
        assert len(results) == 1
        result = results[0]
        assert result.fe > 0
        assert score.calls == runtime.ledger.charged_for(outer)
        if mode == "shared":
            assert result.fe == score.calls
        else:
            assert result.fe == 8
            assert score.calls == 9
    finally:
        runtime.close()


@pytest.mark.parametrize("mode", ["shared", "derived"])
def test_parent_hard_max_fe_stops_local_search_guidance(mode: str) -> None:
    score = _Recorder()
    outer = _problem_with_func(score, hard_max_fe=3)
    termination = max_gen(1) if mode == "shared" else max_fe(8)
    inner = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=termination,
    )
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        problem = strategy.problem if mode == "shared" else strategy.problem.derive()
        results.append(strategy.solve(strategy.inner, key=mode, problem=problem))

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": inner}, generations=1, seed=4
    )
    try:
        runtime.step()
        runtime.step()
        assert len(results) == 1
        assert results[0].finish_reason == "hard_max_fe"
        assert score.calls == runtime.ledger.charged_for(outer) == 3
    finally:
        runtime.close()


def test_inner_part_of_a_copy_is_checked_against_the_caller_problem() -> None:
    score = _Recorder()
    outer = _problem_with_func(score)

    def child_func(x: Any) -> np.ndarray:
        return np.array([2.0 + float(np.sum(np.asarray(x, dtype=float)))])

    decoy = _problem_with_func(lambda x: np.array([1.0]))
    child_problem = _problem_with_func(child_func, source=decoy)
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=child_problem,
    )
    template = Optimizer(
        strategy=_Holder(child),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    seen: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        with pytest.raises(ConfigurationError) as info:
            strategy.solve(
                strategy.template,
                key="copy",
                problem=_problem_with_func(child_func),
                evaluator=SerialEvaluator(),
            )
        seen.append(info.value)

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"template": template}, generations=1, seed=5
    )
    try:
        runtime.step()
        runtime.step()
        assert seen[0].code == "unrelated_problem_shares_function"
        assert "strategy.template.strategy.child" in str(seen[0])
    finally:
        runtime.close()


class _Holder(OptimizationStrategy):
    requires_surrogate = False

    def __init__(self, child: Optimizer) -> None:
        self.child = child

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        limit: Any,
        comparator: Any = None,
    ) -> Proposal:
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        comparator: Any = None,
    ) -> Population:
        pass
        return population


def test_three_level_derived_problem_is_in_the_enclosing_source_chain() -> None:
    score = _Recorder()
    outer = _problem_with_func(score)
    inner = branch_template(2, 1)
    results: list[Any] = []
    charged: dict[str, int] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        first = strategy.problem.derive(lb=[-1.0, -1.0], ub=[1.0, 1.0])
        second = first.derive(lb=[-0.8, -0.8], ub=[0.8, 0.8])
        third = second.derive(lb=[-0.5, -0.5], ub=[0.5, 0.5])
        results.append(strategy.solve(strategy.inner, key="deep", problem=third))
        charged["third"] = runtime.ledger.charged_for(third)
        charged["outer"] = runtime.ledger.charged_for(outer)

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": inner}, generations=1, seed=6
    )
    try:
        drive_to_finish(runtime)
        assert results and results[0].fe > 0
        assert charged["third"] == results[0].fe
        assert charged["outer"] >= results[0].fe
        assert score.calls == charged["outer"]
    finally:
        runtime.close()


@pytest.mark.parametrize("fault", ["shape", "duplicate_id"])
@pytest.mark.parametrize("given_first", [False, True])
def test_refused_copy_leaves_its_key_and_problem_free(
    fault: str, given_first: bool
) -> None:
    outer = branch_sphere_problem(2)
    other = branch_sphere_problem(2)
    box: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        width = 2 if fault == "shape" else 1
        rows = Population(
            [
                PopulationAttribute("x", float, (2,)),
                PopulationAttribute("f", float, (width,)),
                PopulationAttribute("g", float, (0,)),
                PopulationAttribute("cv", float, ()),
                PopulationAttribute("id", np.int64, (), default=-1),
            ],
            2,
        )
        rows._extend_internal(
            {
                "x": np.full((2, 2), 0.1),
                "f": np.ones((2, width)),
                "g": np.empty((2, 0)),
                "cv": np.zeros(2),
                "id": [0, 0 if fault == "duplicate_id" else 1],
            },
            preserve_ids=True,
            allow_duplicate_ids=True,
        )
        with pytest.raises(ValidationError):
            strategy.branch(
                strategy.inner,
                key="same",
                problem=other,
                evaluator=SerialEvaluator() if given_first else None,
                population=rows,
            )
        box["fe"] = strategy.solve(
            strategy.inner,
            key="same",
            problem=other,
            evaluator=None if given_first else SerialEvaluator(),
        ).fe

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": branch_template(2, 1)}, generations=1, seed=7
    )
    try:
        drive_to_finish(runtime)
        assert box["fe"] > 0
    finally:
        runtime.close()


def test_nested_branch_inside_given_evaluator_without_evaluator_names_evaluator() -> (
    None
):
    outer = branch_sphere_problem(2)
    acquisition = _problem_with_func(lambda x: np.array([0.0]))
    leaf = branch_template(1, 1)
    errors: list[ConfigurationError] = []

    class Mid(OptimizationStrategy):
        requires_surrogate = False

        def __init__(self, inner: Optimizer) -> None:
            self.inner = inner

        def propose(
            self,
            population: Any,
            archive: Any,
            *,
            limit: Any,
            comparator: Any = None,
        ) -> Proposal:
            if self.progress.step == 1:
                self.solve(self.inner, key="sub")
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            comparator: Any = None,
        ) -> Population:
            pass
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    middle = Optimizer(
        strategy=Mid(leaf), initializer=RandomInitializer(1, 1), termination=max_gen(1)
    )

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        strategy.solve(
            strategy.middle,
            key="mid",
            problem=acquisition,
            evaluator=SerialEvaluator(),
        )

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"middle": middle}, generations=1, seed=8
    )
    try:
        runtime.step()
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        errors.append(info.value)
        assert errors[0].code == "branch_problem"
        assert "evaluator=" in str(errors[0])
        assert "given evaluator" in str(errors[0])
    finally:
        runtime.close()


def test_copy_inside_a_copy_is_checked_against_every_problem_around_it() -> None:
    score = _Recorder()
    outer = _problem_with_func(score)

    class Mid(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            self.solve(self.inner, key="leaf", problem=_problem_with_func(score))
            return Proposal(candidates=population.empty_like())

    mid = Mid(lambda strategy, progress: None)
    mid.inner = branch_template(1, 1)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                strategy.middle,
                key="mid",
                problem=branch_sphere_problem(2),
                evaluator=SerialEvaluator(),
            )

    runtime, _, _, _ = run_branch_template(
        action,
        outer,
        attrs={
            "middle": Optimizer(
                strategy=mid,
                initializer=RandomInitializer(1, 1),
                termination=max_gen(1),
            )
        },
        generations=1,
        seed=8,
    )
    try:
        runtime.step()
        before = score.calls
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        assert info.value.code == "unrelated_problem_shares_function"
        assert score.calls == before
    finally:
        runtime.close()


def test_copy_population_accepts_standard_float_dtypes() -> None:
    problem = branch_sphere_problem(2)
    inner = branch_template(1, 1)
    seen: list[int] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        rows = Population(
            [
                PopulationAttribute("x", float, (2,)),
                PopulationAttribute("f", float, (1,)),
                PopulationAttribute("g", float, (0,)),
                PopulationAttribute("cv", float, ()),
                PopulationAttribute("id", np.int64, (), default=-1),
            ],
            2,
        )
        for point in ([0.1, 0.2], [0.3, 0.4]):
            rows.append(
                {
                    "x": point,
                    "f": [float(np.sum(np.asarray(point) ** 2))],
                    "g": [],
                    "cv": 0.0,
                }
            )
        result = strategy.solve(
            strategy.inner,
            key="rows",
            population=rows,
        )
        seen.append(result.fe)

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=1, seed=9
    )
    try:
        drive_to_finish(runtime)
        assert seen and seen[0] > 0
    finally:
        runtime.close()


def test_copy_population_without_ids_receives_run_ids() -> None:
    problem = branch_sphere_problem(2)
    inner = branch_template(1, 1)
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        rows = Population(
            [
                PopulationAttribute("x", float, (2,)),
                PopulationAttribute("f", float, (1,)),
                PopulationAttribute("g", float, (0,)),
                PopulationAttribute("cv", float, ()),
            ],
            2,
        )
        for point in ([0.1, 0.2], [0.3, 0.4]):
            rows.append(
                {
                    "x": point,
                    "f": [float(np.sum(np.asarray(point) ** 2))],
                    "g": [],
                    "cv": 0.0,
                }
            )
        result = strategy.solve(inner, key="rows", population=rows)
        seen["fe"] = result.fe
        seen["ids"] = result.population.get_array("id")[
            : len(result.population)
        ].tolist()

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=1, seed=9
    )
    try:
        drive_to_finish(runtime)
    finally:
        runtime.close()
    assert seen["fe"] > 0
    assert seen["ids"]
    assert -1 not in seen["ids"]


def test_three_level_derive_branch_retry_reuses_records_and_values() -> None:
    def run(fail: bool) -> tuple[Any, int, list[str]]:
        score = _Recorder()
        outer = _problem_with_func(score)
        inner = branch_template(2, 1)
        state = {"fail": fail}
        seen: list[Any] = []

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            first = strategy.problem.derive(lb=[-1.0, -1.0], ub=[1.0, 1.0])
            second = first.derive(lb=[-0.8, -0.8], ub=[0.8, 0.8])
            third = second.derive(lb=[-0.5, -0.5], ub=[0.5, 0.5])
            result = strategy.solve(strategy.inner, key="deep", problem=third)
            count = len(result.archive)
            seen.append(
                (
                    result.fe,
                    result.finish_reason,
                    result.archive.get_array("x")[:count].round(9).tolist(),
                    result.archive.get_array("f")[:count].round(9).tolist(),
                )
            )
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("retry after deep branch")

        runtime, _, _, _ = run_branch_template(
            action, outer, attrs={"inner": inner}, generations=1, seed=10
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
        finally:
            runtime.close()
        return seen[-1], score.calls, failures

    clean, clean_calls, clean_failures = run(False)
    failed, failed_calls, failed_failures = run(True)
    assert clean_failures == []
    assert failed_failures == ["retry after deep branch"]
    assert failed == clean
    assert failed_calls == clean_calls


@pytest.mark.parametrize("mode", ["run", "given"])
def test_nested_branches_retry_equals_uninterrupted(mode: str) -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        score = _Recorder()
        outer = _problem_with_func(score)
        state = {"fail": fail}

        class Leaf(OptimizationStrategy):
            requires_surrogate = False

            def __init__(self) -> None:
                self.planner = EvaluateAll()

            def propose(
                self,
                population: Any,
                archive: Any,
                *,
                limit: Any,
                comparator: Any = None,
            ) -> Proposal:
                candidates = population.empty_like(capacity=2)
                candidates.extend(
                    {"x": self.rng.uniform(-1, 1, size=(2, self.problem.dim))}
                )
                return Proposal(
                    candidates=candidates, plan=self.planner.plan(candidates, None)
                )

            def apply_results(
                self,
                results: Any,
                population: Any,
                archive: Any,
                *,
                comparator: Any = None,
            ) -> Population:
                pass
                return population

        class Mid(OptimizationStrategy):
            requires_surrogate = False

            def __init__(self, leaf: Optimizer) -> None:
                self.leaf = leaf
                self.planner = EvaluateAll()

            def propose(
                self,
                population: Any,
                archive: Any,
                *,
                limit: Any,
                comparator: Any = None,
            ) -> Proposal:
                if self.progress.step == 1:
                    first = self.problem.derive()
                    problem = first.derive()
                    evaluator = SerialEvaluator() if mode == "given" else None
                    self.take(
                        self.solve(
                            self.leaf,
                            key="leaf",
                            problem=problem,
                            evaluator=evaluator,
                        )
                    )
                candidates = population.empty_like(capacity=1)
                candidates.extend(
                    {"x": self.rng.uniform(-1, 1, size=(1, self.problem.dim))}
                )
                return Proposal(
                    candidates=candidates, plan=self.planner.plan(candidates, None)
                )

            def apply_results(
                self,
                results: Any,
                population: Any,
                archive: Any,
                *,
                comparator: Any = None,
            ) -> Population:
                pass
                return population

            reads = (
                "progress.step",
                "progress.fe",
                "progress.gen",
                "progress.decision_count",
            )

        class Top(OptimizationStrategy):
            requires_surrogate = False

            def __init__(self, mid: Optimizer) -> None:
                self.mid = mid
                self.planner = EvaluateAll()
                self.result: Any = None

            def propose(
                self,
                population: Any,
                archive: Any,
                *,
                limit: Any,
                comparator: Any = None,
            ) -> Proposal:
                if self.progress.step == 1:
                    if mode == "given":
                        problem = branch_sphere_problem(2)
                        self.result = self.solve(
                            self.mid,
                            key="mid",
                            problem=problem,
                            evaluator=SerialEvaluator(),
                        )
                    else:
                        problem = self.problem.derive()
                        self.result = self.solve(self.mid, key="mid", problem=problem)
                        self.take(self.result)
                    if state["fail"]:
                        state["fail"] = False
                        raise RuntimeError("retry nested branch")
                candidates = population.empty_like(capacity=1)
                candidates.extend(
                    {"x": self.rng.uniform(-1, 1, size=(1, self.problem.dim))}
                )
                return Proposal(
                    candidates=candidates, plan=self.planner.plan(candidates, None)
                )

            def apply_results(
                self,
                results: Any,
                population: Any,
                archive: Any,
                *,
                comparator: Any = None,
            ) -> Population:
                pass
                return population

            reads = (
                "progress.step",
                "progress.fe",
                "progress.gen",
                "progress.decision_count",
            )

        leaf = Optimizer(
            strategy=Leaf(), initializer=RandomInitializer(2, 2), termination=max_gen(1)
        )
        mid = Optimizer(
            strategy=Mid(leaf),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
        )
        top_strategy = Top(mid)
        top = Optimizer(
            strategy=top_strategy,
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
        )
        runtime = _runtime_configured(top, outer, SerialEvaluator(), seed=12)
        failures: list[str] = []
        try:
            while True:
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
            result = top_strategy.result
            count = len(result.archive)
            snapshot = (
                result.fe,
                result.finish_reason,
                result.archive.get_array("x")[:count].round(9).tolist(),
                result.archive.get_array("f")[:count].round(9).tolist(),
                top.observation.fe,
            )
        finally:
            runtime.close()
        return snapshot, score.calls, failures

    clean, clean_calls, clean_failures = run(False)
    failed, failed_calls, failed_failures = run(True)
    assert clean_failures == []
    assert failed_failures == ["retry nested branch"]
    assert failed == clean
    assert failed_calls == clean_calls


def test_publish_keeps_problem_records_referenced_by_requests_and_holds() -> None:
    root = branch_sphere_problem(2)
    p1 = root.derive()
    p2 = p1.derive()
    p3 = p2.derive()

    class Journal:
        def __init__(self) -> None:
            self.restores: list[Any] = []

        def record_restore(self, restore: Any) -> None:
            self.restores.append(restore)

    scope = "strategy.inner/'key'"
    key0 = (f"{scope}/strategy.inner", 0)
    journal = Journal()
    ledger = _EvaluationLedger(SerialEvaluator(), root, namespace="retained")
    ledger.register_problem(Position.root(), root)
    ledger.register_problem(
        Position.parse("strategy.inner"),
        p3,
        branch=True,
        journal=journal,
        scope=scope,
    )
    record = ledger._key_records[key0]
    assert record.problem is p3
    journal.restores[-1]()
    assert p3 not in {item.problem for item in ledger._problem_records.values()}
    assert len(list(ledger._chain(record))) == 4

    p1b = root.derive()
    p2b = p1b.derive()
    p3b = p2b.derive()
    ledger.register_problem(
        Position.parse("strategy.inner"),
        p3b,
        branch=True,
        journal=journal,
        scope=scope,
    )
    reused = ledger._key_records[key0]
    assert reused is record
    assert reused.problem is p3b
    assert reused.source_record is ledger._record_for(p2b)
    assert ledger._record_for(p2b).source_record is ledger._record_for(p1b)
    assert ledger._record_for(p1b).source_record is ledger._record_for(root)

    ledger.issue(
        EvaluationPlan.of(np.array([1], dtype=np.int64)),
        CandidateRows([1]),
        owner=ledger_owner(),
        step=1,
        problem=p3b,
    )
    ledger.poll()
    ledger.publish(0, step=0)
    state = ledger.export_state()
    keys = {tuple(item["key"]) for item in state["problems"]}
    assert {
        ("", 0),
        key0,
        (f"{scope}/strategy.inner", 1),
        (f"{scope}/strategy.inner", 2),
    } <= keys
    restored = _EvaluationLedger.from_state(
        state,
        ledger.evaluator,
        {
            ("", 0): root,
            key0: p3b,
            (f"{scope}/strategy.inner", 1): p2b,
            (f"{scope}/strategy.inner", 2): p1b,
        },
    )
    assert restored.charged_for(p3b) == 1
    assert restored.charged_for(root) == 1

    p4 = root.derive()
    scope2 = "strategy.inner/'held'"
    ledger.register_problem(
        Position.parse("strategy.inner"),
        p4,
        branch=True,
        scope=scope2,
    )
    hold = ledger.hold_budget(1, problem=p4)
    ledger.publish(0, step=1)
    state = ledger.export_state()
    held_key = (f"{scope2}/strategy.inner", 0)
    assert held_key in {tuple(item["key"]) for item in state["problems"]}
    restored = _EvaluationLedger.from_state(
        state,
        ledger.evaluator,
        {
            ("", 0): root,
            held_key: p4,
            key0: p3b,
            (f"{scope}/strategy.inner", 1): p2b,
            (f"{scope}/strategy.inner", 2): p1b,
        },
    )
    assert [item.rows for item in restored.holds] == [hold.rows]


def test_retry_with_another_source_record_uses_a_new_key() -> None:
    def value(x: Any) -> np.ndarray:
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    source_a = _problem_with_func(value)
    source_b = _problem_with_func(value)
    derived_a = source_a.derive(hard_max_fe=5)
    derived_b = source_b.derive(hard_max_fe=5)
    ledger = _EvaluationLedger(SerialEvaluator(), source_a, namespace="sources")

    class Journal:
        def __init__(self) -> None:
            self.restores: list[Any] = []

        def record_restore(self, restore: Any) -> None:
            self.restores.append(restore)

    scope = "strategy.inner/'same'"
    journal = Journal()
    ledger.register_problem(Position.root(), source_a)
    ledger.register_problem(
        Position.parse("strategy.inner"),
        derived_a,
        branch=True,
        journal=journal,
        scope=scope,
    )
    old = ledger._key_records[(f"{scope}/strategy.inner", 0)]
    assert old.problem is derived_a
    journal.restores[-1]()

    # The second source is registered only outside the ledger's root chain.
    other_position = Position.parse("strategy.other")
    ledger.register_problem(other_position, source_b, scope=scope)
    ledger.register_problem(
        Position.parse("strategy.inner"),
        derived_b,
        branch=True,
        journal=journal,
        scope=scope,
    )
    current = ledger._record_for(derived_b)
    assert current is not old
    assert current.key != old.key
    assert current.source_record is ledger._record_for(source_b)


@pytest.mark.parametrize(
    "holder_type, default",
    [(_ModeHolder, _DefaultMode.DEFAULT), (_ReduceHolder, SHARED_DEFAULT)],
)
def test_branch_copy_keeps_an_enum_or_reduce_default(
    holder_type: type[Component], default: Any
) -> None:
    holder = holder_type()
    template = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
    )
    setattr(template, "holder", holder)
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copied = strategy.branch(strategy.template, key="marker")
            seen["holder"] = getattr(copied, "holder")

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"template": template},
        generations=1,
        seed=13,
    )
    try:
        drive_to_finish(runtime)
        copied_holder = seen["holder"]
        assert copied_holder is not holder
        assert copied_holder.marker is default
        assert copied_holder.is_default is True
    finally:
        runtime.close()

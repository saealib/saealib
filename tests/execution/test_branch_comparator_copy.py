"""Comparators a branch copy keeps, rechooses, and carries parameters to."""

from __future__ import annotations

from typing import Any

from _support.branch_templates import Caller, branch_template
from _support.problems import branch_sphere_problem
from _support.run_copies import run_copy
from _support.strategy_nodes import ScriptedStrategy

from saealib import RandomInitializer, SerialEvaluator, max_gen
from saealib.comparators import SingleObjectiveComparator
from saealib.execution._driver import _Runtime
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.islands import Islands
from saealib.population import Population
from saealib.strategies import OptimizationStrategy


class _Branching(Caller):
    def __init__(self, template: Any, branch_problem: Any) -> None:
        super().__init__(lambda strategy, progress: None)
        self.inner = template
        self.branch_problem = branch_problem
        self.children: list[Any] = []

    def propose(self, population, archive, *, limit, comparator=None):
        if self.progress.step == 1:
            self.children.append(
                self.branch(self.inner, key="copy", problem=self.branch_problem)
            )
        return super().propose(population, archive, limit=limit, comparator=comparator)

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


class _BranchingStrategy(ScriptedStrategy):
    def __init__(
        self, template: Any, branch_problem: Any, *, branch_step: int = 1
    ) -> None:
        super().__init__(n=1)
        self.inner = template
        self.branch_problem = branch_problem
        self.branch_step = branch_step
        self.branched: list[Any] = []

    def propose(self, population, archive, *, limit, comparator=None):
        if self.progress.step == self.branch_step:
            self.branched.append(
                self.branch(self.inner, key="copy", problem=self.branch_problem)
            )
        return super().propose(population, archive, limit=limit, comparator=comparator)

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def _branching_runtime(
    template: Any, outer_problem: Any, branch_problem: Any
) -> tuple[_Runtime, _Branching]:
    caller = _Branching(template, branch_problem)
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(3)
    )
    runtime = _Runtime(root, outer_problem, SerialEvaluator(), seed=1)
    return runtime, caller


def _branching_strategy_runtime(
    template: Any, outer_problem: Any, branch_problem: Any, *, branch_step: int
) -> tuple[_Runtime, _BranchingStrategy]:
    caller = _BranchingStrategy(template, branch_problem, branch_step=branch_step)
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(5)
    )
    runtime = _Runtime(root, outer_problem, SerialEvaluator(), seed=1)
    return runtime, caller


def test_a_branch_copy_uses_a_template_comparator_replaced_at_run_time() -> None:
    outer = branch_sphere_problem(2)
    runtime, caller = _branching_runtime(
        branch_template(1, 1), outer, branch_sphere_problem(2, direction=1.0)
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        template = caller.inner
        replacement = SingleObjectiveComparator()
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(template.comparator), replacement)
        )
        assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement)
        assert template.comparator is replacement
        child = caller.children[0]
        assert child.comparator is not replacement
        assert child.comparator.direction.tolist() == [1.0]
    finally:
        runtime.close()


def test_branch_default_comparator_uses_its_problem_and_written_values() -> None:
    outer = branch_sphere_problem(2)
    branch_problem = branch_sphere_problem(2, direction=1.0)
    runtime, caller = _branching_runtime(branch_template(1, 1), outer, branch_problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        template = caller.inner
        assert template.comparator.direction.tolist() == [-1.0]
        runtime.request(
            SetParameter(
                runtime.tree.position_of(template.comparator.constraint_rule),
                "eps_cv",
                0.25,
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert template.comparator.constraint_rule.eps_cv == 0.25
        child = caller.children[0]
        assert child.comparator.direction.tolist() == [1.0]
        assert child.comparator.constraint_rule.eps_cv == 0.25
        assert child.comparator is not template.comparator
    finally:
        runtime.close()


def test_branch_explicit_comparator_copy_keeps_written_values() -> None:
    outer = branch_sphere_problem(2)
    template = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(3),
        comparator=SingleObjectiveComparator(),
    )
    runtime, caller = _branching_runtime(
        template, outer, branch_sphere_problem(2, direction=1.0)
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(
            SetParameter(
                runtime.tree.position_of(template.comparator.constraint_rule),
                "eps_cv",
                0.25,
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert template.comparator.constraint_rule.eps_cv == 0.25
        child = caller.children[0]
        assert child.comparator.direction.tolist() == [1.0]
        assert child.comparator.constraint_rule.eps_cv == 0.25
        assert child.comparator is not template.comparator
    finally:
        runtime.close()


def test_a_nested_template_branch_rechooses_each_default_comparator() -> None:
    inner = branch_template(1, 1)

    class Nesting(OptimizationStrategy):
        requires_surrogate = False

        def __init__(self, inner: Optimizer) -> None:
            self.inner = inner

        def propose(self, population, archive, *, limit, comparator=None):
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            pass
            return population

    outer_template = Optimizer(
        strategy=Nesting(inner),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    runtime, caller = _branching_runtime(
        outer_template,
        branch_sphere_problem(2),
        branch_sphere_problem(2, direction=1.0),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert outer_template.comparator.direction.tolist() == [-1.0]
        assert inner.comparator.direction.tolist() == [-1.0]
        assert runtime.step() is StepStatus.ADVANCED
        copied = caller.children[0]
        assert copied.comparator.direction.tolist() == [1.0]
        assert copied.strategy.inner.comparator.direction.tolist() == [1.0]
    finally:
        runtime.close()


def test_an_islands_template_branch_rechooses_each_island_comparator() -> None:
    def island() -> Optimizer:
        return Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
        )

    template = Islands(
        [island(), island()],
        topology=[[0, 1], [0, 1]],
        migration_interval=1,
        migration_size=1,
    )
    runtime, caller = _branching_runtime(
        template, branch_sphere_problem(2), branch_sphere_problem(2, direction=1.0)
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert [
            island_value.comparator.direction.tolist()
            for island_value in template.islands
        ] == [[-1.0], [-1.0]]
        assert runtime.step() is StepStatus.ADVANCED
        copied = caller.children[0]
        assert [
            island_value.comparator.direction.tolist()
            for island_value in copied.islands
        ] == [[1.0], [1.0]]
    finally:
        runtime.close()


def test_returning_an_original_default_comparator_keeps_it_explicit() -> None:
    outer = branch_sphere_problem(2)
    branch_problem = branch_sphere_problem(2, direction=1.0)
    template = branch_template(1, 1)
    runtime, caller = _branching_strategy_runtime(
        template, outer, branch_problem, branch_step=2
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        original = template.comparator
        assert original.direction.tolist() == [-1.0]
        position = runtime.tree.position_of(original)
        explicit = SingleObjectiveComparator()
        runtime.request(ReplaceComponent(position, explicit))
        assert runtime.step() is StepStatus.ADVANCED
        explicit = run_copy(runtime, explicit)
        assert template.comparator is explicit
        runtime.request(ReplaceComponent(position, original))
        assert runtime.step() is StepStatus.ADVANCED
        assert template.comparator is original
        child = caller.branched[0]
        assert child.comparator.direction.tolist() == [1.0]
        assert child.comparator is not original
    finally:
        runtime.close()


def test_a_moved_default_comparator_keeps_its_framework_default_mark() -> None:
    outer = branch_sphere_problem(2)
    branch_problem = branch_sphere_problem(2, direction=1.0)
    template = branch_template(1, 1)
    runtime, caller = _branching_runtime(template, outer, branch_problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        original = template.comparator
        replacement = Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
        )
        replacement.comparator = SingleObjectiveComparator()
        template_position = runtime.tree.position_of(template)
        comparator_position = runtime.tree.position_of(original)
        runtime.request(ReplaceComponent(template_position, replacement))
        runtime.request(ReplaceComponent(comparator_position, original))
        assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement)
        assert caller.inner is replacement
        assert replacement.comparator is not original
        child = caller.children[0]
        assert child.comparator.direction.tolist() == [1.0]
    finally:
        runtime.close()


def test_a_branch_of_a_branch_copy_rechooses_its_default_comparator() -> None:
    created: list[Any] = []

    class Nesting(OptimizationStrategy):
        requires_surrogate = False

        def __init__(self, inner: Optimizer) -> None:
            self.inner = inner

        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                created.append(
                    self.branch(
                        self.inner,
                        key="nested",
                        problem=branch_sphere_problem(2, direction=1.0),
                    )
                )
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

    inner = branch_template(1, 1)
    outer_template = Optimizer(
        strategy=Nesting(inner),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )

    class Outer(Caller):
        def __init__(self, outer: Any) -> None:
            super().__init__(lambda strategy, progress: None)
            self.outer = outer

        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                copied = self.branch(
                    self.outer,
                    key="outer",
                    problem=branch_sphere_problem(2, direction=1.0),
                )
                copied.step_once()
                copied.step_once()
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    caller = Outer(outer_template)
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(3)
    )
    runtime = _Runtime(root, branch_sphere_problem(2), SerialEvaluator(), seed=1)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert created
        grandchild = created[0]
        assert grandchild.comparator.direction.tolist() == [1.0]
    finally:
        runtime.close()


def test_a_branch_copy_keeps_a_replaced_rule_when_rechoosing_default() -> None:
    from saealib import Penalty

    outer = branch_sphere_problem(2)
    runtime, caller = _branching_runtime(
        branch_template(1, 1), outer, branch_sphere_problem(2)
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        rule_position = runtime.tree.position_of(
            caller.inner.comparator.constraint_rule
        )
        runtime.request(ReplaceComponent(rule_position, Penalty(7.0)))
        assert runtime.step() is StepStatus.ADVANCED
        child = caller.children[0]
        assert isinstance(child.comparator.constraint_rule, Penalty)
        assert child.comparator.constraint_rule.weight == 7.0
    finally:
        runtime.close()

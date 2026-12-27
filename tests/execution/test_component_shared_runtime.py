"""Shared values, their start values, rollback, replacement, and checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.branch_templates import Caller
from _support.driven_runtimes import ScriptedOptimizer
from _support.problems import branch_sphere_problem, sphere_problem_bounded_by_five
from _support.scripted_evaluators import ScriptedEvaluator
from _support.shared_accuracy import (
    shared_accuracy_problem,
    shared_accuracy_surrogate,
)
from _support.strategy_nodes import RefillingStrategy, ScriptedStrategy

from saealib import (
    GA,
    CrossoverSBX,
    DirectStrategy,
    EvaluationLimits,
    Islands,
    MutationPolynomial,
    Optimizer,
    Problem,
    RandomInitializer,
    SerialEvaluator,
    TerminationCondition,
    TournamentSelection,
    TruncationSelection,
    max_gen,
    max_steps,
)
from saealib.component import Component
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
)
from saealib.execution import ReplaceComponent, SetParameter
from saealib.execution.driving import Proposal, StepStatus
from saealib.strategies import OptimizationStrategy
from saealib.surrogate.accuracy import (
    RMSE,
    KFoldAccuracyEvaluator,
    LOOAccuracyEvaluator,
)
from saealib.surrogate.manager import GlobalSurrogateManager, LocalSurrogateManager
from saealib.surrogate.training_set import KNNObjectiveSet


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _ga(mutation: Any = None) -> GA:
    return GA(
        CrossoverSBX(prob=0.9, eta=15),
        MutationPolynomial(eta=20) if mutation is None else mutation,
        TournamentSelection(2),
        TruncationSelection(),
    )


class _FitManagerOnce(OptimizationStrategy):
    requires_surrogate = False

    def __init__(self, manager: Any) -> None:
        self.manager = manager

    def propose(self, population, archive, *, progress, limit, comparator=None):
        del comparator
        self.manager.fit(archive, progress=progress)
        return Proposal(candidates=population.empty_like(capacity=0), generations=0)

    def apply_results(
        self, results, population, archive, *, progress, comparator=None
    ) -> None:
        del results, population, archive, progress, comparator


def _increment_mutation(seen: list[Any], label: str = "m") -> MutationPolynomial:
    class IncrementMutation(MutationPolynomial):
        reads_shared = ("v",)
        writes_shared = ("v",)

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            before = self.shared["v"]
            seen.append((label, before))
            self.shared["v"] = before + 1
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    return IncrementMutation(eta=20)


def _scripted_strategy(events: list[tuple[str, int, Any]]) -> ScriptedStrategy:
    class SharedScriptedStrategy(ScriptedStrategy):
        reads_shared = ("v",)
        writes_shared = ("v",)

        def propose(self, population, archive, *, progress, limit, comparator=None):
            before = self.shared["v"]
            events.append(("propose", progress.step, before))
            self.shared["v"] = before + 1
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ):
            before = self.shared["v"]
            events.append(("apply", progress.step, before))
            self.shared["v"] = before + 1
            return super().apply_results(
                results,
                population,
                archive,
                progress=progress,
                comparator=comparator,
            )

    return SharedScriptedStrategy(n=2)


def _refilling_strategy(events: list[tuple[str, int, Any]]) -> RefillingStrategy:
    class SharedRefillingStrategy(RefillingStrategy):
        reads_shared = ("v",)
        writes_shared = ("v",)

        def propose(self, population, archive, *, progress, limit, comparator=None):
            before = self.shared["v"]
            events.append(("propose", progress.step, before))
            self.shared["v"] = before + 1
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ):
            before = self.shared["v"]
            events.append(("apply", progress.step, before))
            self.shared["v"] = before + 1
            return super().apply_results(
                results,
                population,
                archive,
                progress=progress,
                comparator=comparator,
            )

    return SharedRefillingStrategy(n=1)


def test_shared_start_values_copy_arrays_and_are_handed_out_read_only(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[list[float], list[float]]] = []

    class ReadsArrays(MutationPolynomial):
        reads_shared = ("v", "pair")

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            vector = self.shared["v"]
            pair = self.shared["pair"][0]
            seen.append((vector.tolist(), pair.tolist()))
            with pytest.raises(ValueError):
                vector[0] = 9.0
            with pytest.raises(ValueError):
                pair[0] = 9.0
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    vector = np.array([1.0, 2.0], dtype=float)
    pair = np.array([3.0, 4.0], dtype=float)
    values = {"v": vector, "pair": (pair,)}
    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga(ReadsArrays(eta=20))),
        initializer=RandomInitializer(2, 2),
        termination=max_steps(2),
        shared=values,
    )
    vector[0] = 99.0
    pair[0] = 88.0
    values["v"] = np.array([7.0, 8.0])
    values["pair"] = (np.array([9.0, 10.0]),)
    assert vector.flags.writeable is True
    assert pair.flags.writeable is True

    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        mutation = runtime.optimizer.strategy.algorithm.mutation
        assert mutation.shared["v"].flags.writeable is False
        assert mutation.shared["pair"][0].flags.writeable is False
        assert runtime.optimizer._shared_values["v"].tolist() == [1.0, 2.0]
        assert runtime.optimizer._shared_values["pair"][0].tolist() == [3.0, 4.0]

    assert seen == [([1.0, 2.0], [3.0, 4.0])]
    assert vector.flags.writeable is True
    assert pair.flags.writeable is True


def test_two_runs_of_one_optimizer_start_from_its_unchanged_start_values(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[str, Any]] = []
    unused = np.array([1.0, 2.0])
    start = {"v": 0, "unused": unused}
    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga(_increment_mutation(seen))),
        initializer=RandomInitializer(2, 2),
        termination=max_steps(3),
        shared=start,
    )

    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()
        assert runtime.optimizer._shared_values["v"] == 0
    first = [value for _, value in seen]
    seen.clear()
    with checked_runtime(optimizer, seed=2) as runtime:
        runtime.run()
        assert runtime.optimizer._shared_values["v"] == 0
    second = [value for _, value in seen]

    assert len(first) >= 1
    assert first[0] == 0
    assert second == first
    assert start["v"] == 0
    assert start["unused"] is unused
    assert unused.flags.writeable is True


def test_islands_keep_independent_shared_values(checked_runtime: Any) -> None:
    seen: list[tuple[str, Any]] = []
    problem = sphere_problem_bounded_by_five()

    def island(label: str, value: int) -> Optimizer:
        return Optimizer(
            problem.derive(),
            strategy=DirectStrategy(algorithm=_ga(_increment_mutation(seen, label))),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared={"v": value},
        )

    root = Islands(
        [island("a", 0), island("b", 10)],
        problem=problem,
        migration_interval=0,
    )
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()

    assert seen == [("a", 0), ("b", 10)]


def test_solve_and_branch_copies_start_from_template_start_values(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[str, Any]] = []
    template = Optimizer(
        strategy=DirectStrategy(algorithm=_ga(_increment_mutation(seen, "copy"))),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        shared={"v": 5},
    )

    class SharedCaller(Caller):
        reads_shared = ("v",)
        writes_shared = ("v",)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        strategy.shared["v"] = 21
        result = strategy.solve(strategy.template, key="solve")
        assert result.fe > 0
        branch = strategy.branch(strategy.template, key="branch")
        assert branch.strategy.algorithm.mutation.shared["v"] == 5
        branch.step_once()
        branch.step_once()
        assert branch.strategy.algorithm.mutation.shared["v"] == 6
        assert strategy.shared["v"] == 21

    caller = SharedCaller(action)
    caller.template = template
    outer = Optimizer(
        branch_sphere_problem(),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        shared={"v": 20},
    )
    with checked_runtime(outer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.strategy.shared["v"] == 21
        assert runtime.optimizer._shared_values["v"] == 20
        assert runtime.optimizer.strategy.template._shared_values["v"] == 5

    assert seen == [("copy", 5), ("copy", 5)]


def test_shared_writes_roll_back_and_retry_in_synchronous_evaluation(
    checked_runtime: Any,
) -> None:
    events: list[tuple[str, int, Any]] = []
    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=_scripted_strategy(events),
        termination=max_steps(4),
        shared={"v": 0},
    )
    with checked_runtime(optimizer, seed=1, evaluator=SerialEvaluator()) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        assert strategy.shared["v"] == 2
        strategy.fail_apply_on[len(strategy.applied) + 1] = RuntimeError("step refused")
        with pytest.raises(RuntimeError, match="step refused"):
            runtime.step()
        assert strategy.shared["v"] == 2
        strategy.fail_apply_on.clear()
        assert runtime.step() is StepStatus.ADVANCED
        assert strategy.shared["v"] == 4

    assert events[-4:] == [
        ("propose", 1, 2),
        ("apply", 1, 3),
        ("propose", 1, 2),
        ("apply", 1, 3),
    ]


def test_shared_writes_roll_back_and_retry_in_asynchronous_batch_evaluation(
    checked_runtime: Any,
) -> None:
    events: list[tuple[str, int, Any]] = []
    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=_scripted_strategy(events),
        termination=max_steps(4),
        shared={"v": 0},
    )
    with checked_runtime(optimizer, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        assert strategy.shared["v"] == 2
        strategy.fail_apply_on[len(strategy.applied) + 1] = RuntimeError("step refused")
        with pytest.raises(RuntimeError, match="step refused"):
            runtime.step()
        assert strategy.shared["v"] == 2
        strategy.fail_apply_on.clear()
        assert runtime.step() is StepStatus.ADVANCED
        assert strategy.shared["v"] == 4

    assert events[-4:] == [
        ("propose", 1, 2),
        ("apply", 1, 3),
        ("propose", 1, 2),
        ("apply", 1, 3),
    ]


def test_shared_writes_roll_back_and_retry_in_refilling_evaluation(
    checked_runtime: Any,
) -> None:
    class LimitedEvaluator(ScriptedEvaluator):
        evaluation_limits = EvaluationLimits(max_pending=2)

    events: list[tuple[str, int, Any]] = []
    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=_refilling_strategy(events),
        termination=max_steps(4),
        shared={"v": 0},
    )
    with checked_runtime(optimizer, seed=1, evaluator=LimitedEvaluator()) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        assert strategy.shared["v"] == 3
        strategy.fail_on_propose[len(strategy.proposed) + 1] = RuntimeError(
            "proposal refused"
        )
        with pytest.raises(RuntimeError, match="proposal refused"):
            runtime.step()
        assert strategy.shared["v"] == 3
        before_retry = list(events)
        strategy.fail_on_propose.clear()
        assert runtime.step() is StepStatus.ADVANCED
        assert strategy.shared["v"] == 5
        assert events[len(before_retry) :] == [
            ("apply", 2, 3),
            ("propose", 2, 4),
        ]


class _StartArgumentSharedOptimizer(Optimizer):
    def __init__(
        self,
        strategy: Any = None,
        initializer: Any = None,
        termination: Any = None,
        comparator: Any = None,
        repair: Any = None,
        violation_aggregator: Any = None,
        *,
        start: int = 3,
        label: str = "x",
    ) -> None:
        self.start = start
        self.label = label
        super().__init__(
            strategy=strategy or ScriptedStrategy(n=1),
            initializer=initializer or RandomInitializer(1, 1),
            termination=termination or max_gen(1),
            comparator=comparator,
            repair=repair,
            violation_aggregator=violation_aggregator,
            shared={"v": start},
        )


class _PoppedKeywordSharedOptimizer(Optimizer):
    def __init__(
        self,
        strategy: Any = None,
        initializer: Any = None,
        termination: Any = None,
        comparator: Any = None,
        repair: Any = None,
        violation_aggregator: Any = None,
        label: str = "x",
        **kwargs: Any,
    ) -> None:
        shared = kwargs.pop("shared", None)
        self.label = label
        self.kwargs = kwargs
        super().__init__(
            strategy=strategy or ScriptedStrategy(n=1),
            initializer=initializer or RandomInitializer(1, 1),
            termination=termination or max_gen(1),
            comparator=comparator,
            repair=repair,
            violation_aggregator=violation_aggregator,
            shared=shared,
            **kwargs,
        )


def _template_runner(inner: Optimizer) -> tuple[Optimizer, Caller]:
    caller = Caller(lambda strategy, progress: None)
    caller.template = inner
    root = Optimizer(
        _problem(),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    return root, caller


def test_rebuilding_an_optimizer_keeps_its_shared_values(checked_runtime: Any) -> None:
    inner = _StartArgumentSharedOptimizer(start=3, label="x")
    root, _ = _template_runner(inner)
    with checked_runtime(root, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        prepared = runtime.optimizer.strategy.template
        runtime.request(SetParameter("strategy.template", "label", "y"))
        runtime.step()
        rebuilt = runtime.optimizer.strategy.template
        assert rebuilt is not prepared
        assert rebuilt.label == "y"
        assert rebuilt._shared_values == {"v": 3}


def test_rebuilding_an_optimizer_that_would_change_shared_values_is_refused(
    checked_runtime: Any,
) -> None:
    inner = _StartArgumentSharedOptimizer(start=3, label="x")
    root, _ = _template_runner(inner)
    with checked_runtime(root, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        prepared = runtime.optimizer.strategy.template
        with pytest.raises(ConfigurationError) as refused:
            runtime.request(SetParameter("strategy.template", "start", 7))
        assert refused.value.code == "parameter_change_refused"
        assert "shared values would change" in str(refused.value)
        assert runtime.optimizer.strategy.template is prepared
        assert prepared._shared_values == {"v": 3}


def test_rebuilding_a_popped_keyword_optimizer_would_not_drop_shared_values(
    checked_runtime: Any,
) -> None:
    inner = _PoppedKeywordSharedOptimizer(label="x", shared={"v": 5})
    root, _ = _template_runner(inner)
    with checked_runtime(root, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        prepared = runtime.optimizer.strategy.template
        with pytest.raises(ConfigurationError) as refused:
            runtime.request(SetParameter("strategy.template", "label", "y"))
        assert refused.value.code == "parameter_change_refused"
        assert prepared._shared_values == {"v": 5}
        assert runtime.optimizer.strategy.template is prepared


def test_replacing_a_component_keeps_shared_values(checked_runtime: Any) -> None:
    seen: list[tuple[str, Any]] = []
    old = _increment_mutation(seen, "old")

    class ReplacementMutation(MutationPolynomial):
        reads_shared = ("v",)
        writes_shared = ("v",)

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            before = self.shared["v"]
            seen.append(("new", before))
            self.shared["v"] = before + 1
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga(old)),
        initializer=RandomInitializer(2, 2),
        termination=max_steps(10),
        shared={"v": 10},
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.strategy.algorithm.mutation.shared["v"] == 11
        runtime.request(
            ReplaceComponent("strategy.algorithm.mutation", ReplacementMutation(eta=20))
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.strategy.algorithm.mutation.shared["v"] == 12
        assert runtime.optimizer._shared_values["v"] == 10

    assert seen == [("old", 10), ("new", 11)]


def test_shared_declarations_are_checked_before_run_and_at_replacement(
    checked_runtime: Any,
) -> None:
    class MissingReader(MutationPolynomial):
        reads_shared = ("missing",)

    def optimizer(mutation: Any, shared: Any = None) -> Optimizer:
        return Optimizer(
            _problem(),
            strategy=DirectStrategy(algorithm=_ga(mutation)),
            initializer=RandomInitializer(2, 2),
            termination=max_steps(4),
            shared=shared,
        )

    with (
        pytest.raises(ConfigurationError) as refused,
        checked_runtime(optimizer(MissingReader(eta=20)), seed=0),
    ):
        pass
    assert refused.value.code == "unknown_shared_value"
    assert any(
        diagnostic.code == "unknown_shared_value" and "shared=" in diagnostic.message
        for diagnostic in refused.value.diagnostics
    )

    valid = optimizer(MutationPolynomial(eta=20), {"other": 1})
    with checked_runtime(valid, seed=0, on_rejection="stop") as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(
            ReplaceComponent("strategy.algorithm.mutation", MissingReader(eta=20))
        )
        with pytest.raises(ReplacementRejectedError) as rejected:
            runtime.step()
        assert [d.code for d in rejected.value.diagnostics] == ["unknown_shared_value"]


def test_templates_use_their_own_shared_start_values_when_checked(
    checked_runtime: Any,
) -> None:
    class MissingReader(MutationPolynomial):
        reads_shared = ("missing",)

    caller = Caller(lambda strategy, progress: None)
    caller.template = Optimizer(
        strategy=DirectStrategy(algorithm=_ga(MissingReader(eta=20))),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
    )
    outer = Optimizer(
        _problem(),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        shared={"missing": 1},
    )
    with (
        pytest.raises(ConfigurationError) as refused,
        checked_runtime(outer, seed=0),
    ):
        pass
    assert refused.value.code == "unknown_shared_value"
    assert any(
        diagnostic.code == "unknown_shared_value"
        and str(diagnostic.path).startswith("strategy.template")
        for diagnostic in refused.value.diagnostics
    )


def test_two_components_writing_the_same_shared_value_are_refused(
    checked_runtime: Any,
) -> None:
    class Writer(Component):
        writes_shared = ("v",)

    class Other(Component):
        pass

    def optimizer(second: Component) -> Optimizer:
        root = Optimizer(
            _problem(),
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_steps(4),
            shared={"v": 0},
        )
        root.first = Writer()
        root.second = second
        return root

    with (
        pytest.raises(ConfigurationError) as refused,
        checked_runtime(optimizer(Writer()), seed=0),
    ):
        pass
    assert refused.value.code == "shared_value_written_twice"
    assert any(
        diagnostic.code == "shared_value_written_twice"
        for diagnostic in refused.value.diagnostics
    )

    with checked_runtime(optimizer(Other()), seed=0, on_rejection="stop") as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(ReplaceComponent("second", Writer()))
        with pytest.raises(ReplacementRejectedError) as rejected:
            runtime.step()
        assert [d.code for d in rejected.value.diagnostics] == [
            "shared_value_written_twice"
        ]


def test_shared_declaration_property_is_checked_before_the_run(
    checked_runtime: Any,
) -> None:
    seen: list[Any] = []

    class PropertyMutation(MutationPolynomial):
        def __init__(self, reads: Any, writes: Any = ()) -> None:
            super().__init__(eta=20)
            self._reads = reads
            self._writes = writes

        @property
        def reads_shared(self) -> Any:
            return self._reads

        @property
        def writes_shared(self) -> Any:
            return self._writes

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            seen.append(self.shared["v"])
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    def optimizer(mutation: Any) -> Optimizer:
        return Optimizer(
            _problem(),
            strategy=DirectStrategy(algorithm=_ga(mutation)),
            initializer=RandomInitializer(2, 2),
            termination=max_steps(2),
            shared={"v": 7},
        )

    with (
        pytest.raises(ConfigurationError) as refused,
        checked_runtime(
            optimizer(PropertyMutation(reads="used", writes=("v",))), seed=0
        ),
    ):
        pass
    assert refused.value.code == "unknown_declared_value"

    with checked_runtime(
        optimizer(PropertyMutation(reads=("v",), writes=("v",))), seed=0
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
    assert seen == [7]


def test_subclass_shared_declaration_replaces_inherited_value(
    checked_runtime: Any,
) -> None:
    seen: list[Any] = []

    class BaseMutation(MutationPolynomial):
        reads_shared = ("a",)

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            seen.append(self.shared["b"])
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    class SubMutation(BaseMutation):
        reads_shared = ("b",)

    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga(SubMutation(eta=20))),
        initializer=RandomInitializer(2, 2),
        termination=max_steps(2),
        shared={"b": 7},
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
    assert seen == [7]


def test_reading_shared_outside_a_step_works(checked_runtime: Any) -> None:
    seen: list[tuple[str, Any]] = []

    class ReadingTermination(TerminationCondition):
        reads_shared = ("v",)

        def __init__(self) -> None:
            self.reads: list[Any] = []

        def is_terminated(self, state: Any) -> bool:
            self.reads.append(self.shared["v"])
            return state.step >= 2

    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga(_increment_mutation(seen))),
        initializer=RandomInitializer(2, 2),
        termination=ReadingTermination(),
        shared={"v": 3},
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        mutation = runtime.optimizer.strategy.algorithm.mutation
        assert mutation.shared["v"] == 5
        assert runtime.optimizer.termination.reads == [3, 4, 5]

    assert seen == [("m", 3), ("m", 4)]


def test_writing_shared_in_a_termination_is_refused(checked_runtime: Any) -> None:
    class WritingTermination(TerminationCondition):
        writes_shared = ("v",)

        def __init__(self) -> None:
            pass

        def is_terminated(self, state: Any) -> bool:
            self.shared["v"] = 1
            return state.step >= 1

    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga()),
        initializer=RandomInitializer(2, 2),
        termination=WritingTermination(),
        shared={"v": 0},
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as refused:
            runtime.step()
        assert refused.value.code == "shared_write_outside_step"


def test_writing_shared_outside_a_step_is_refused(checked_runtime: Any) -> None:
    seen: list[tuple[str, Any]] = []
    mutation = _increment_mutation(seen)
    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga(mutation)),
        initializer=RandomInitializer(2, 2),
        termination=max_steps(4),
        shared={"v": 0},
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        bound = runtime.optimizer.strategy.algorithm.mutation
        with pytest.raises(ConfigurationError) as refused:
            bound.mutate_batch(np.zeros((1, 2)), (np.full(2, -1.0), np.full(2, 1.0)))
        assert refused.value.code == "shared_write_outside_step"
        assert bound.shared["v"] == 0
    assert seen == [("m", 0)]


def test_writing_another_components_shared_view_is_refused(
    checked_runtime: Any,
) -> None:
    class Writer(Component):
        writes_shared = ("v",)

    class WritingStrategy(ScriptedStrategy):
        helper: Any

        def propose(self, population, archive, *, progress, limit, comparator=None):
            self.helper.shared["v"] = 1
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

    strategy = WritingStrategy(n=2)
    strategy.helper = Writer()
    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=strategy,
        termination=max_steps(2),
        shared={"v": 0},
    )
    with checked_runtime(optimizer, seed=0, evaluator=ScriptedEvaluator()) as runtime:
        with pytest.raises(ConfigurationError) as refused:
            runtime.step()
        assert refused.value.code == "shared_write_outside_step"


@pytest.mark.parametrize("writes", [False, True], ids=["reader", "writer"])
@pytest.mark.parametrize("kind", ["kfold", "loo", "local"])
def test_accuracy_copies_start_from_current_shared_values_in_a_run(
    checked_runtime: Any, kind: str, writes: bool
) -> None:
    events: list[tuple[Any, ...]] = []
    surrogate = shared_accuracy_surrogate(events, writes=writes)
    if kind == "kfold":
        manager = GlobalSurrogateManager(
            surrogate,
            accuracy_evaluator=KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3),
        )
    elif kind == "loo":
        manager = GlobalSurrogateManager(
            surrogate, accuracy_evaluator=LOOAccuracyEvaluator(metrics=[RMSE()])
        )
    else:
        manager = LocalSurrogateManager(
            surrogate,
            KNNObjectiveSet(3),
            accuracy_evaluator=KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3),
        )
    optimizer = Optimizer(
        shared_accuracy_problem(),
        strategy=_FitManagerOnce(manager),
        initializer=RandomInitializer(4, 4),
        termination=max_steps(2),
        shared={"v": 5},
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimizer.strategy.manager.surrogate.shared["v"] == 5

    fits = [event[1] for event in events if event[0] == "fit"]
    predicts = [event[1] for event in events if event[0] == "predict"]
    copies = 3 if kind == "kfold" else 4
    assert len(fits) == copies + (0 if kind == "local" else 1)
    assert len(predicts) == copies
    assert set(fits) == {5}
    assert set(predicts) == {5}
    if writes:
        assert {event[2] for event in events if event[0] == "predict"} == {6}

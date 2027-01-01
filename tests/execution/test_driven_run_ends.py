"""A driven run ends when its proposal is empty or its initial rows do not fit."""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured, attach_limits
from _support.branch_templates import Caller, branch_template
from _support.composite_optimizers import island_optimizer
from _support.driven_runtimes import ScriptedOptimizer
from _support.driven_runtimes import polling_runtime as _make_refill
from _support.polling_evaluators import PollEvaluator
from _support.problems import sphere_problem_bounded_by_five
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import RefillingStrategy, ScriptedStrategy

from saealib import RandomInitializer, SerialEvaluator, max_fe, max_gen
from saealib.callback import InitialEvaluationStartEvent, PostEvaluationRequestEvent
from saealib.exceptions import ConfigurationError
from saealib.execution._driver import _Runtime
from saealib.execution._ledger import (
    EvaluationPlan,
    PlannedEvaluation,
)
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.islands import Islands
from saealib.initializer import Initializer
from saealib.population import Population
from saealib.problem import Problem


def _counted_problem(
    func: Any, *, hard_max_fe: int | None = None
) -> tuple[Problem, dict[str, int]]:
    calls = {"n": 0}

    def counted(x: Any) -> np.ndarray:
        calls["n"] += 1
        return func(x)

    return (
        Problem(
            func=counted,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
            hard_max_fe=hard_max_fe,
        ),
        calls,
    )


def _drive(runtime: _Runtime, cap: int = 100) -> list[StepStatus]:
    statuses = []
    for _ in range(cap):
        status = runtime.step()
        statuses.append(status)
        if status is StepStatus.FINISHED:
            return statuses
    raise AssertionError("the run did not finish")


def _drive_with_garbage_collection(runtime: _Runtime, cap: int = 200) -> int:
    for step in range(1, cap + 1):
        status = runtime.step()
        gc.collect()
        if status is StepStatus.FINISHED:
            return step
    raise AssertionError("the run did not finish")


def test_an_unstarted_empty_proposal_names_the_strategy(checked_runtime) -> None:
    from _support.strategy_builders import baseline_ga

    from saealib import SteadyStateStrategy

    problem = sphere_problem_bounded_by_five()
    optimizer = Optimizer(
        problem,
        strategy=SteadyStateStrategy(algorithm=baseline_ga(problem)),
        initializer=None,
        termination=max_gen(5),
    )
    with (
        pytest.raises(
            ConfigurationError,
            match=r"SteadyStateStrategy.*population is empty.*no candidates were "
            r"proposed.*use an initializer, or a strategy that proposes candidates "
            r"from an empty population",
        ),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()


def test_a_strategy_that_proposes_candidates_from_an_empty_population_runs(
    checked_runtime,
) -> None:
    from _support.run_components import Source

    from saealib.evaluation_planner import EvaluateAll
    from saealib.strategy import OptimizationStrategy

    class FromNothing(OptimizationStrategy):
        _required_children = ("algorithm",)

        def __init__(self) -> None:
            self.algorithm = Source(scale=1.0)

        def propose(self, population, archive, *, limit, comparator=None):
            del limit
            candidates = self.algorithm.ask(
                population, archive, n_offspring=2, comparator=comparator
            )
            return Proposal(
                candidates=candidates,
                plan=EvaluateAll().plan(candidates, None),
                generations=1,
            )

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    problem = sphere_problem_bounded_by_five()
    optimizer = Optimizer(
        problem,
        strategy=FromNothing(),
        initializer=None,
        termination=max_fe(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert state.fe == 2
    assert len(state.archive) == 2


def test_an_unstarted_empty_proposal_with_stored_rows_finishes(
    checked_runtime,
) -> None:
    class Stored(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            candidates = population.empty_like(capacity=2)
            candidates.extend(
                {
                    "x": np.array([[0.0, 0.0], [1.0, 1.0]]),
                    "f": np.array([[0.0], [1.0]]),
                }
            )
            return candidates

    problem = sphere_problem_bounded_by_five()
    node = ScriptedStrategy(
        n=0, plan_factory=lambda strategy, offspring: EvaluationPlan()
    )
    optimizer = Optimizer(
        problem,
        strategy=node,
        initializer=Stored(),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert state.fe == 0
    assert state.finish_reason == "empty_proposal"
    assert len(state.archive) == 2


def test_an_unstarted_empty_proposal_with_archived_rows_only_is_refused(
    checked_runtime,
) -> None:
    class ArchiveOnly(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del limit
            for i, x in enumerate(([0.0, 0.0], [1.0, 1.0])):
                archive.add(
                    x=np.asarray(x, dtype=float),
                    f=[float(np.sum(np.asarray(x) ** 2))],
                    cv=0.0,
                    id=1000 + i,
                )
            return population.empty_like(capacity=0)

    problem = sphere_problem_bounded_by_five()
    node = ScriptedStrategy(
        n=0, plan_factory=lambda strategy, offspring: EvaluationPlan()
    )
    optimizer = Optimizer(
        problem,
        strategy=node,
        initializer=ArchiveOnly(),
        termination=max_gen(2),
    )
    with (
        pytest.raises(
            ConfigurationError,
            match=r"ScriptedStrategy.*population is empty.*no candidates were "
            r"proposed",
        ),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()


def test_a_nonempty_archive_and_a_strategy_that_proposes_still_runs(
    checked_runtime,
) -> None:
    class StoredArchive(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del limit
            for i, x in enumerate(([0.0, 0.0], [1.0, 1.0])):
                archive.add(
                    x=np.asarray(x, dtype=float),
                    f=[float(np.sum(np.asarray(x) ** 2))],
                    cv=0.0,
                    id=1000 + i,
                )
            return population.empty_like(capacity=0)

    problem = sphere_problem_bounded_by_five()
    node = ScriptedStrategy(n=2)
    optimizer = Optimizer(
        problem,
        strategy=node,
        initializer=StoredArchive(),
        termination=max_fe(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert state.fe == 2
    assert len(state.archive) >= 2


def test_an_unstarted_empty_proposal_with_population_only_is_refused(
    checked_runtime,
) -> None:
    class PopulationOnly(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            for _ in range(2):
                population.append({"x": np.zeros(2), "f": np.array([1.0]), "cv": 0.0})
            return population.empty_like(capacity=0)

    problem = sphere_problem_bounded_by_five()
    node = ScriptedStrategy(
        n=0, plan_factory=lambda strategy, offspring: EvaluationPlan()
    )
    optimizer = Optimizer(
        problem,
        strategy=node,
        initializer=PopulationOnly(),
        termination=max_gen(2),
    )
    with (
        pytest.raises(
            ConfigurationError,
            match=r"ScriptedStrategy.*empty.*no candidates were proposed",
        ),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()


@pytest.mark.parametrize(
    "mode", ["empty_inner", "own_problem", "own_problem_with_population"]
)
def test_an_idle_inner_optimization_does_not_refuse_the_outer_run(
    checked_runtime, mode: str
) -> None:
    from saealib.algorithm.base import Algorithm
    from saealib.evaluation_planner import EvaluateAll
    from saealib.strategy import (
        DirectStrategy,
        OptimizationStrategy,
    )

    class Idle(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return population.empty_like(capacity=0)

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    class EmptyInitializer(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            return population.empty_like(capacity=0)

    class FixedInitializer(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            candidates = population.empty_like(capacity=3)
            candidates.extend({"x": np.array([[0.1], [0.2], [0.3]])})
            return candidates

    class Source(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            candidates = population.empty_like(capacity=2)
            candidates.extend({"x": self.rng.uniform(size=(2, 1))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    class Outer(OptimizationStrategy):
        _required_children = ("algorithm",)

        def __init__(self, template) -> None:
            self.algorithm = Source()
            self.template = template
            self.inner_results: list[tuple[int, str | None, int]] = []

        def propose(self, population, archive, *, limit, comparator=None):
            del limit
            kwargs: dict[str, Any] = {}
            if mode in {"own_problem", "own_problem_with_population"}:
                kwargs["problem"] = Problem(
                    lambda x: np.array([float(np.asarray(x)[0] ** 2)]),
                    dim=1,
                    n_obj=1,
                    direction=np.array([-1.0]),
                    lb=[0.0],
                    ub=[1.0],
                )
                kwargs["evaluator"] = SerialEvaluator()
            if mode == "own_problem_with_population":
                kwargs["population"] = population
            result = self.solve(self.template, key=0, **kwargs)
            self.inner_results.append(
                (result.fe, result.finish_reason, len(result.population))
            )
            candidates = self.algorithm.ask(
                population, archive, n_offspring=2, comparator=comparator
            )
            return Proposal(
                candidates=candidates,
                plan=EvaluateAll().plan(candidates, None),
                generations=1,
            )

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            del results, archive, comparator
            return population

    problem = Problem(
        lambda x: np.array([float(np.asarray(x)[0])]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    template = Optimizer(
        strategy=DirectStrategy(2, algorithm=Idle()),
        initializer=EmptyInitializer(),
        termination=max_gen(3),
    )
    initializer = None if mode == "empty_inner" else FixedInitializer()
    termination = max_fe(4) if mode == "empty_inner" else max_fe(7)
    optimizer = Optimizer(
        problem,
        strategy=Outer(template),
        initializer=initializer,
        termination=termination,
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
        inner_results = list(runtime.optimizer.strategy.inner_results)
    assert state.fe == (4 if mode == "empty_inner" else 7)
    assert state.finish_reason == "termination"
    assert inner_results
    assert inner_results[0][1] == "empty_proposal"
    if mode == "own_problem_with_population":
        assert inner_results[0][2] == 3
    else:
        assert inner_results[0][2] == 0


def test_an_unused_template_does_not_change_an_empty_proposal_finish() -> None:
    def run(with_template: bool) -> tuple[str | None, int, int]:
        problem, calls = _counted_problem(
            lambda x: np.array([float(np.sum(np.asarray(x) ** 2))])
        )
        caller = Caller(lambda strategy, progress: None)
        if with_template:
            caller.inner = branch_template(1, 2)
        root = Optimizer(
            strategy=caller, initializer=RandomInitializer(2, 2), termination=max_fe(50)
        )
        runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=1)
        try:
            _drive(runtime, cap=20)
            return (
                runtime.optimization.finish_reason,
                runtime.optimization.step_index,
                calls["n"],
            )
        finally:
            runtime.close()

    without = run(False)
    with_template = run(True)
    assert without == with_template
    assert without == ("empty_proposal", 2, 2)


def test_an_empty_refill_proposal_ignores_an_unused_template() -> None:
    class EmptyAfterStart(RefillingStrategy):
        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            if self.progress.step == 0:
                return super().propose(
                    population,
                    archive,
                    limit=limit,
                    comparator=comparator,
                )
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    outcomes: list[tuple[str | None, int]] = []
    for with_template in (False, True):
        node = EmptyAfterStart(n=1)
        if with_template:
            node.inner = branch_template(1, 2)
        runtime = _make_refill(node, PollEvaluator(delay=0), max_pending=2, seed=3)
        try:
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.FINISHED
            outcomes.append(
                (runtime.optimization.finish_reason, runtime.optimization.step_index)
            )
        finally:
            runtime.close()
    assert outcomes == [("empty_proposal", 1), ("empty_proposal", 1)]


def test_an_empty_proposal_after_a_branch_call_advances() -> None:
    template = branch_template(1, 2)
    problem = sphere_problem_bounded_by_five()

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.branch(strategy.inner, key="held")

    caller = Caller(action)
    caller.inner = template
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(2)
    )
    runtime = _runtime_configured(root, problem, ScriptedEvaluator(), seed=2)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.finish_reason is None
    finally:
        runtime.close()


def test_a_retry_that_proposes_other_rows_ends_at_the_shortfall() -> None:
    plans = {"n": 0}

    def plan_factory(strategy: ScriptedStrategy, offspring: Any) -> EvaluationPlan:
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        plans["n"] += 1
        if plans["n"] == 1:
            return EvaluationPlan.of(ids)
        if plans["n"] == 2:
            return EvaluationPlan(
                requests=(
                    PlannedEvaluation(candidate_ids=ids[:2]),
                    PlannedEvaluation(candidate_ids=ids[2:]),
                )
            )
        return EvaluationPlan.of(ids)

    node = ScriptedStrategy(n=4, plan_factory=plan_factory)
    node.fail_apply_on[2] = RuntimeError("the delivery refused")
    problem, calls = _counted_problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        hard_max_fe=8,
    )
    evaluator = ScriptedEvaluator()
    runtime = _runtime_configured(
        ScriptedOptimizer(strategy=node), problem, evaluator, seed=7
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="the delivery refused"):
            runtime.step()
        applied_before = list(node.applied)
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert runtime.ledger.charged == calls["n"] == 8
        assert node.applied == applied_before
        limits = [limit for _, progress, limit in node.calls if progress.step == 1]
        assert limits == [4, 4]
    finally:
        runtime.close()


def test_a_child_initialization_shortfall_finishes_without_evaluating() -> None:
    problem, calls = _counted_problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        hard_max_fe=10,
    )
    inner = branch_template(4, 4, vary=False)
    outcomes: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step in (1, 2):
            result = strategy.solve(strategy.inner, key=f"s{progress.step}")
            outcomes.append(
                (result.finish_reason, len(result.population), len(result.archive))
            )

    caller = Caller(action)
    caller.inner = inner
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(2)
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=4)
    try:
        statuses = _drive(runtime, cap=20)
        assert statuses[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason is not None
        assert len(outcomes) == 2
        assert outcomes[-1] == ("hard_max_fe", 0, 0)
        assert calls["n"] == runtime.ledger.charged <= 10
    finally:
        runtime.close()


def test_a_user_initializer_shortfall_finishes_without_evaluating() -> None:
    class ThreeRows(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            candidates = population.empty_like(capacity=3)
            candidates.extend({"x": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])})
            return candidates

    problem, calls = _counted_problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        hard_max_fe=2,
    )
    root = Optimizer(
        strategy=ScriptedStrategy(n=1), initializer=ThreeRows(), termination=max_gen(2)
    )
    runtime = _runtime_configured(
        root, problem, SerialEvaluator(), seed=5, history_channels=("summary",)
    )
    events: list[Any] = []
    runtime.callbacks.register(InitialEvaluationStartEvent, events.append)
    runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert runtime.optimization.observation.finish_reason == "hard_max_fe"
        assert runtime.optimization.step_index == 0
        assert runtime.optimization.observation.step == 0
        assert len(runtime.optimization.observation.population) == 0
        assert len(runtime.optimization.observation.archive) == 0
        assert runtime.ledger.charged == calls["n"] == 0
        assert events == []
        history = runtime.optimization.history
        assert history is not None
        assert not any(len(values) for values in history.channel("summary").values())
    finally:
        runtime.close()


def test_a_built_run_refuses_an_optimization_short_of_its_initial_rows() -> None:
    def plain() -> Any:
        return Optimizer(
            strategy=ScriptedStrategy(n=2),
            initializer=RandomInitializer(4, 4),
            termination=max_gen(2),
        )

    def held_template() -> Any:
        class Holder(Optimizer):
            _required_children = ()

            def __init__(self, inner: Optimizer) -> None:
                super().__init__(strategy=None, initializer=None, termination=None)
                self.inner = inner

            def initialize(self, population, archive, pareto_archive, *, limit):
                return Proposal(candidates=population.empty_like())

            def propose(self, population, archive, pareto_archive, *, limit):
                return Proposal(candidates=population.empty_like())

            def apply_results(self, results, population, archive, pareto_archive):
                pass
                return population

        inner = Optimizer(
            strategy=ScriptedStrategy(n=2),
            initializer=RandomInitializer(4, 4),
            termination=max_gen(2),
            problem=sphere_problem_bounded_by_five().derive(hard_max_fe=3),
        )
        return Holder(inner)

    def island() -> Any:
        inner = Optimizer(
            strategy=ScriptedStrategy(n=2),
            initializer=RandomInitializer(4, 4),
            termination=max_gen(2),
            problem=sphere_problem_bounded_by_five().derive(hard_max_fe=3),
        )
        return Islands([inner], migration_interval=0)

    cases = [
        (plain, "root", None),
        (held_template, "inner", None),
        (island, "islands[0]", None),
    ]
    for build, position, budget in cases:
        problem = sphere_problem_bounded_by_five()
        if budget is not None:
            problem = problem.derive(hard_max_fe=budget)
        if position == "root":
            problem = problem.derive(hard_max_fe=3)
        evaluator = ScriptedEvaluator()
        with pytest.raises(ConfigurationError) as raised:
            _runtime_configured(build(), problem, evaluator, seed=6)
        message = str(raised.value)
        assert position in message
        assert "needs 4 initial evaluations" in message
        assert evaluator.submitted == []


def test_a_declared_initial_population_shortfall_skips_the_initializer() -> None:
    called: list[int] = []

    class Declared(Initializer):
        n_init_population = 3

        def initial_candidates(self, population, archive, *, limit):
            called.append(1)
            candidates = population.empty_like(capacity=3)
            candidates.extend({"x": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])})
            return candidates

    problem, calls = _counted_problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        hard_max_fe=3,
    )
    inner = Optimizer(
        strategy=ScriptedStrategy(n=1), initializer=Declared(), termination=max_gen(1)
    )
    outcomes: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="short")
            outcomes.append(
                (
                    result.finish_reason,
                    len(result.population),
                    len(result.archive),
                    result.step,
                )
            )

    caller = Caller(action)
    caller.inner = inner
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(2, 2), termination=max_gen(1)
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=6)
    events: list[Any] = []
    runtime.callbacks.register(InitialEvaluationStartEvent, events.append)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        events.clear()
        statuses = _drive(runtime, cap=20)
        assert statuses[-1] is StepStatus.FINISHED
        assert outcomes == [("hard_max_fe", 0, 0, 0)]
        assert called == []
        assert events == []
        assert calls["n"] == runtime.ledger.charged == 2
    finally:
        runtime.close()


def test_a_strategy_plan_refused_by_the_budget_finishes_the_run() -> None:
    problem, calls = _counted_problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        hard_max_fe=2,
    )
    node = ScriptedStrategy(n=4)
    runtime = _runtime_configured(
        ScriptedOptimizer(strategy=node), problem, ScriptedEvaluator(), seed=7
    )
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert runtime.ledger.charged == calls["n"] == 0
        assert node.applied == []
    finally:
        runtime.close()


def test_empty_islands_initialization_advances_to_the_stop_check() -> None:
    runtime = _runtime_configured(
        Islands([]), sphere_problem_bounded_by_five(), ScriptedEvaluator(), seed=8
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.observation.step == 0
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.optimization.observation.step == 0
    finally:
        runtime.close()


def test_taking_rows_in_a_later_step_keeps_the_run_alive() -> None:
    problem = sphere_problem_bounded_by_five()
    solved: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            solved.append(strategy.solve(strategy.inner, key="take"))
        elif progress.step == 2:
            strategy.take(solved[0])

    caller = Caller(action)
    caller.inner = branch_template(1, 1, vary=False)
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(10)
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=9)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        taken = [
            int(value)
            for value in runtime.optimization.observation.archive.get_array("id")
        ]
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert set(taken) <= set(
            int(value)
            for value in runtime.optimization.observation.archive.get_array("id")
        )
    finally:
        runtime.close()


def test_refill_results_arriving_do_not_make_an_empty_proposal_advance() -> None:
    class EmptyNext(RefillingStrategy):
        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            self.calls = 0

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            self.calls += 1
            if self.calls <= 2:
                return super().propose(
                    population,
                    archive,
                    limit=limit,
                    comparator=comparator,
                )
            return Proposal(candidates=population.empty_like())

    node = EmptyNext(n=2)
    runtime = _make_refill(node, PollEvaluator(delay=0), max_pending=4, seed=10)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert runtime.ledger.outstanding() == 0
    finally:
        runtime.close()


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_a_refill_propose_delivers_its_initial_evaluation_start(fails: bool) -> None:
    class CallingInitial(ScriptedStrategy):
        supports_async_refill = True

        def __init__(self) -> None:
            super().__init__(n=1)
            self.extra = RandomInitializer(1, 1, seed=3)

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            if self.progress.step >= 1:
                self.extra.initial_candidates(population, archive, limit=limit)
                if fails:
                    raise RuntimeError("proposal refused")
                return Proposal(candidates=population.empty_like(capacity=0))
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

    root = Optimizer(
        strategy=CallingInitial(),
        initializer=RandomInitializer(1, 1, seed=2),
        termination=max_gen(5),
    )
    runtime = _runtime_configured(
        root,
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
        max_pending=4,
    )
    events: list[Any] = []
    runtime.callbacks.register(InitialEvaluationStartEvent, events.append)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(events) == 1
        if fails:
            with pytest.raises(RuntimeError, match="proposal refused"):
                runtime.step()
        else:
            assert runtime.step() is StepStatus.FINISHED
            assert runtime.optimization.finish_reason == "empty_proposal"
        assert len(events) == 2
        assert all(event.candidates_x.shape == (1, 2) for event in events)
    finally:
        runtime.close()


def test_a_child_waiting_for_results_finishes_its_step_in_the_parent() -> None:
    class Parent(Optimizer):
        _required_children = ()

        def __init__(self, child: Optimizer) -> None:
            super().__init__(strategy=None, initializer=None, termination=max_gen(5))
            self.child = child

        def initialize(self, population, archive, pareto_archive, *, limit) -> Proposal:
            return Proposal(candidates=population.empty_like())

        def propose(self, population, archive, pareto_archive, *, limit) -> Proposal:
            if self.progress.step == 1:
                self.child.step_once()
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self, results, population, archive, pareto_archive
        ) -> Population:
            pass
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(5),
        problem=sphere_problem_bounded_by_five(),
    )
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 3
    runtime = _runtime_configured(
        Parent(child), sphere_problem_bounded_by_five(), evaluator, seed=12
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert child.observation.fe == 1
        child_state = runtime._optimizations[child.observation.position]
        assert child_state.open_step is None
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
    finally:
        runtime.close()


def test_a_planner_that_selects_nothing_warns_once_and_the_run_goes_on(
    checked_runtime,
) -> None:
    problem = sphere_problem_bounded_by_five()
    optimizer = Optimizer(
        problem,
        strategy=ScriptedStrategy(
            n=1, plan_factory=lambda strategy, offspring: EvaluationPlan()
        ),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(105),
    )
    with (
        checked_runtime(optimizer, seed=1) as runtime,
        pytest.warns(
            RuntimeWarning,
            match=r"ScriptedStrategy: 100 consecutive steps evaluated nothing.*"
            r"may not end.*max_steps\(\.\.\.\) or max_gen\(\.\.\.\)",
        ) as caught,
    ):
        state = runtime.run()
    assert len(caught) == 1
    assert state.finish_reason == "termination"
    assert state.step == 105


def test_the_warning_is_not_repeated_when_evaluation_resumes(checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    calls = {"n": 0}

    def plan(strategy, offspring):
        calls["n"] += 1
        if calls["n"] == 110:
            ids = np.asarray(
                offspring.get_array("id")[: len(offspring)], dtype=np.int64
            )
            return EvaluationPlan.of(ids)
        return EvaluationPlan()

    optimizer = Optimizer(
        problem,
        strategy=ScriptedStrategy(n=1, plan_factory=plan),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(220),
    )
    with (
        checked_runtime(optimizer, seed=2) as runtime,
        pytest.warns(RuntimeWarning, match="100 consecutive") as caught,
    ):
        state = runtime.run()
    assert len(caught) == 1
    assert state.finish_reason == "termination"
    assert state.step == 220


def test_islands_whose_children_evaluate_do_not_warn(checked_runtime) -> None:
    root_problem = sphere_problem_bounded_by_five()
    islands = [
        island_optimizer(
            sphere_problem_bounded_by_five(),
            [[float(index), 0.0]],
            generations=105,
        )
        for index in range(2)
    ]
    root = Islands(islands, migration_interval=0, problem=root_problem)
    with checked_runtime(root, seed=3) as runtime:
        state = runtime.run()
        finishes = [
            island.observation.finish_reason for island in runtime.optimizer.islands
        ]
    assert finishes == ["termination", "termination"]
    assert state.finish_reason == "children_finished"
    assert state.step >= 105


def test_a_strategy_that_evaluates_only_through_solve_does_not_warn(
    checked_runtime,
) -> None:
    problem = sphere_problem_bounded_by_five()
    inner_problem = Problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    caller = Caller(
        lambda strategy, progress: strategy.solve(
            strategy.inner, key="inner", problem=inner_problem
        )
    )
    caller.inner = branch_template(1, 1)
    optimizer = Optimizer(
        problem,
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(105),
    )
    with checked_runtime(optimizer, seed=4) as runtime:
        state = runtime.run()
    assert state.finish_reason == "termination"
    assert state.step == 105
    assert state.fe == 1


def test_solve_with_a_new_problem_every_step_does_not_warn(checked_runtime) -> None:
    def new_problem() -> Problem:
        return Problem(
            lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
        )

    caller = Caller(
        lambda strategy, progress: strategy.solve(
            strategy.inner, key=f"step-{progress.step}", problem=new_problem()
        )
    )
    caller.inner = branch_template(1, 1)
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(105),
    )
    with checked_runtime(optimizer, seed=9) as runtime:
        steps = _drive_with_garbage_collection(runtime)
        state = runtime.optimizer.observation
    assert steps >= 105
    assert state.finish_reason == "termination"
    assert state.step == 105


def test_branch_with_a_new_problem_every_step_does_not_warn() -> None:
    def new_problem() -> Problem:
        return Problem(
            lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
        )

    def action(strategy: Caller, progress: Any) -> None:
        copied = strategy.branch(
            strategy.inner,
            key=f"step-{progress.step}",
            problem=new_problem(),
            evaluator=SerialEvaluator(),
        )
        while copied.step_once() is not StepStatus.FINISHED:
            pass

    caller = Caller(action)
    caller.inner = branch_template(1, 1)
    problem = sphere_problem_bounded_by_five()
    optimizer = Optimizer(
        problem,
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(105),
    )
    runtime = _runtime_configured(optimizer, problem, SerialEvaluator(), seed=10)
    try:
        steps = _drive_with_garbage_collection(runtime)
        state = runtime.optimization.observation
    finally:
        runtime.close()
    assert steps >= 105
    assert state.finish_reason == "termination"
    assert state.step == 105


def test_evaluations_by_an_inner_optimization_of_a_shared_problem_do_not_warn(
    checked_runtime,
) -> None:
    problem, calls = _counted_problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))])
    )
    caller = Caller(
        lambda strategy, progress: strategy.solve(
            strategy.inner, key=f"step-{progress.step}", problem=problem
        )
    )
    caller.inner = branch_template(1, 1)
    optimizer = Optimizer(
        problem,
        strategy=caller,
        initializer=None,
        termination=max_gen(105),
    )
    with checked_runtime(optimizer, seed=11) as runtime:
        steps = _drive_with_garbage_collection(runtime)
        state = runtime.optimizer.observation
    assert steps >= 105
    assert state.finish_reason == "termination"
    assert state.step == 105
    assert calls["n"] >= steps - 1


def test_committed_steps_while_an_evaluation_is_outstanding_do_not_warn(
    checked_runtime,
) -> None:
    class StallWhileWaiting(RefillingStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                return super().propose(
                    population,
                    archive,
                    limit=limit,
                    comparator=comparator,
                )
            offspring = population.empty_like(capacity=1)
            offspring.append({})
            self.generator.fill(offspring)
            return Proposal(candidates=offspring, plan=EvaluationPlan(), generations=1)

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    problem = sphere_problem_bounded_by_five()
    optimizer = Optimizer(
        problem,
        strategy=StallWhileWaiting(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(105),
    )
    evaluator = attach_limits(ScriptedEvaluator(), max_pending=2)
    evaluator.delays[2] = 120
    with checked_runtime(optimizer, evaluator=evaluator, seed=8) as runtime:
        for _ in range(102):
            assert runtime.step() is StepStatus.ADVANCED
        state = runtime.run()
    assert state.finish_reason == "termination"


def test_an_evaluation_every_50_steps_does_not_warn(checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    calls = {"n": 0}

    def plan(strategy, offspring):
        calls["n"] += 1
        if calls["n"] % 50 == 0:
            ids = np.asarray(
                offspring.get_array("id")[: len(offspring)], dtype=np.int64
            )
            return EvaluationPlan.of(ids)
        return EvaluationPlan()

    optimizer = Optimizer(
        problem,
        strategy=ScriptedStrategy(n=1, plan_factory=plan),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(210),
    )
    with checked_runtime(optimizer, seed=5) as runtime:
        state = runtime.run()
    assert state.finish_reason == "termination"
    assert state.step == 210
    assert calls["n"] >= 200


def test_a_failed_and_retried_step_counts_once(checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    node = ScriptedStrategy(
        n=1, plan_factory=lambda strategy, offspring: EvaluationPlan()
    )
    node.fail_on_call[100] = RuntimeError("retry the step")
    optimizer = Optimizer(
        problem,
        strategy=node,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(101),
    )
    with checked_runtime(optimizer, seed=6) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        for _ in range(99):
            assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="retry the step"):
            runtime.step()
        with pytest.warns(RuntimeWarning, match="100 consecutive") as caught:
            assert runtime.step() is StepStatus.ADVANCED
        assert len(caught) == 1
        state = runtime.run()
    assert state.finish_reason == "termination"
    assert state.step == 101


def test_an_island_initialization_shortfall_finishes_that_island_only() -> None:
    base, calls = _counted_problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))])
    )
    shared = base.derive(hard_max_fe=3)
    islands = [
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            problem=shared.derive(),
        )
        for _ in range(2)
    ]
    root = Islands(islands, migration_interval=0)
    runtime = _runtime_configured(root, base, SerialEvaluator(), seed=7)
    try:
        statuses = _drive(runtime, cap=20)
        assert statuses[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "children_finished"
        assert islands[1].observation.finish_reason == "hard_max_fe"
        assert len(islands[1].observation.population) == 0
        assert len(islands[1].observation.archive) == 0
        assert islands[0].observation.finish_reason is not None
        assert calls["n"] == runtime.ledger.charged_for(shared) <= 3
    finally:
        runtime.close()

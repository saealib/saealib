"""Runtime builders that drive the test strategies over a problem."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from _evaluator_limits import _runtime_configured

from _support.collection_helpers import SAMPLE_GENOMES
from _support.component_fixtures import FixedRows
from _support.evaluation_plans import FidelityPlanPlanner
from _support.polling_evaluators import PollEvaluator
from _support.problems import (
    multi_objective_sphere_problem,
    sphere_problem_bounded_by_five,
)
from _support.recording_strategies import RecordingStepStrategy
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import baseline_ga
from _support.strategy_nodes import (
    CapturingStrategy,
    ProbeStrategy,
    RefillingStrategy,
    ScaledStrategy,
    ScriptedStrategy,
)
from saealib import RandomInitializer, max_gen
from saealib.component import Component
from saealib.evaluator import (
    Evaluator,
    SerialEvaluator,
)
from saealib.execution.driving import Optimizer
from saealib.problem import Problem
from saealib.strategy.direct import DirectStrategy


class ScriptedOptimizer(Optimizer):
    """Run a test strategy, whose own proposal shapes step 0 as well.

    The runtime asks the optimizer for step 0; the built-in optimizer would ask
    an initializer for the candidates and evaluate all of them in one request,
    while these tests script the rows and the plan through the strategy.
    """

    def initialize(self, population, archive, pareto_archive, *, limit):
        assert self.strategy is not None
        return self.strategy.propose(population, archive, limit=limit)

    def apply_results(self, results, population, archive, pareto_archive):
        assert self.strategy is not None
        return self.strategy.apply_results(results, population, archive)


def scripted_optimizer_root(
    strategy: ScriptedStrategy | Optimizer | None, termination: Any = None
) -> Optimizer:
    """Return the root the test runtime drives."""
    node = ScriptedStrategy() if strategy is None else strategy
    if isinstance(node, Optimizer):
        return node
    return ScriptedOptimizer(strategy=node, termination=termination)


def scripted_runtime(
    strategy: ScriptedStrategy | Optimizer | None = None,
    evaluator: Evaluator | None = None,
    termination: Any = None,
    **options: Any,
) -> Any:
    problem = sphere_problem_bounded_by_five()
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(
        scripted_optimizer_root(strategy, termination),
        problem,
        ScriptedEvaluator() if evaluator is None else evaluator,
        seed=options.pop("seed", 11),
        **options,
    )


def polling_runtime(
    node: RefillingStrategy,
    evaluator: Evaluator | None = None,
    termination: Any = None,
    **options: Any,
) -> Any:
    root = (
        node
        if isinstance(node, Optimizer)
        else ScriptedOptimizer(strategy=node, termination=termination)
    )
    problem = sphere_problem_bounded_by_five()
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(
        root,
        problem,
        PollEvaluator() if evaluator is None else evaluator,
        seed=options.pop("seed", 13),
        **options,
    )


@contextmanager
def strategy_runtime_context(
    problem: Problem,
    strategy: Any,
    evaluator: Any = None,
    *,
    initializer: Any = None,
    termination: Any = None,
    seed: int = 11,
    **options: Any,
):
    repair = options.pop("repair", None)
    violation_aggregator = options.pop("violation_aggregator", None)
    root = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(8, 5) if initializer is None else initializer,
        termination=max_gen(2) if termination is None else termination,
        repair=repair,
        violation_aggregator=violation_aggregator,
    )
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    run = _runtime_configured(
        root,
        problem,
        SerialEvaluator() if evaluator is None else evaluator,
        seed=seed,
        **options,
    )
    try:
        yield run
    finally:
        run.close()


class ProposingScriptedOptimizer(ScriptedOptimizer):
    def propose(self, population, archive, pareto_archive, *, limit):
        assert self.strategy is not None
        return self.strategy.propose(population, archive, limit=limit)


def commit_runtime(
    first: Component | None = None,
    second: Component | None = None,
    *,
    evaluator: Any = None,
    fail_on: tuple[int, ...] = (),
    seed: int = 11,
    termination: Any = None,
    **options: Any,
) -> Any:
    node = ScaledStrategy(first, second, fail_on=list(fail_on))
    root = (
        node
        if isinstance(node, Optimizer)
        else ScriptedOptimizer(strategy=node, termination=termination)
    )
    problem = sphere_problem_bounded_by_five()
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(
        root,
        problem,
        SerialEvaluator() if evaluator is None else evaluator,
        seed=seed,
        **options,
    )


def injection_runtime(
    problem: Problem | None = None,
    *,
    evaluator: Any = None,
    hard_max_fe: int | None = None,
    on_rejection: str = "continue",
) -> Any:
    chosen = sphere_problem_bounded_by_five() if problem is None else problem
    if hard_max_fe is not None:
        chosen = chosen.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(
        ProposingScriptedOptimizer(strategy=CapturingStrategy()),
        chosen,
        SerialEvaluator() if evaluator is None else evaluator,
        seed=11,
        on_rejection=on_rejection,
    )


def algorithm_runtime(
    problem: Problem,
    evaluator: Any,
    strategy: Any,
    *,
    initializer: Any = None,
    termination: Any = None,
    **options: Any,
) -> Any:
    repair = options.pop("repair", None)
    root = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(8, 5) if initializer is None else initializer,
        termination=max_gen(2) if termination is None else termination,
        repair=repair,
    )
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(root, problem, evaluator, seed=5, **options)


def strategy_runtime(
    problem: Problem,
    evaluator: Any,
    strategy: Any,
    *,
    initializer: Any = None,
    termination: Any = None,
    **options: Any,
) -> Any:
    root = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(8, 5) if initializer is None else initializer,
        termination=max_gen(2) if termination is None else termination,
    )
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(root, problem, evaluator, seed=7, **options)


def probe_runtime(
    strategy: Any,
    problem: Problem | None = None,
    *,
    seed: int = 11,
    on_rejection: str = "continue",
) -> Any:
    return _runtime_configured(
        scripted_optimizer_root(strategy),
        sphere_problem_bounded_by_five() if problem is None else problem,
        ScriptedEvaluator(),
        seed=seed,
        on_rejection=on_rejection,
    )


@contextmanager
def probe_context(
    action: Any,
    *,
    problem: Problem | None = None,
    empty: bool = False,
    seed: int = 11,
    on_rejection: str = "continue",
    **children: object,
):
    probe = ProbeStrategy(action, empty=empty, **children)
    runtime = probe_runtime(probe, problem, seed=seed, on_rejection=on_rejection)
    try:
        yield runtime, probe
    finally:
        runtime.close()


def recording_initializer_runtime(
    initializer: Any,
    problem: Problem | None = None,
    *,
    comparator: Any = None,
    evaluator: Any = None,
    **options: Any,
):
    node = RecordingStepStrategy()
    root = Optimizer(strategy=node, initializer=initializer, comparator=comparator)
    chosen = multi_objective_sphere_problem() if problem is None else problem
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        chosen = chosen.derive(hard_max_fe=hard_max_fe)
    runtime = _runtime_configured(
        root,
        chosen,
        ScriptedEvaluator() if evaluator is None else evaluator,
        seed=options.pop("seed", 91),
        **options,
    )
    return node, runtime


@contextmanager
def open_relay_runtime(
    root: Optimizer,
    problem: Problem,
    evaluator: Any = None,
    *,
    seed: int = 1,
):
    runtime = _runtime_configured(
        root,
        problem,
        ScriptedEvaluator() if evaluator is None else evaluator,
        seed=seed,
    )
    try:
        yield runtime
    finally:
        runtime.close()


def direct_promotion_optimizer(
    problem,
    *,
    n_offspring: int = 2,
    generations: int = 1,
    planner=None,
    hard_max_fe: int | None = None,
):
    planner = (
        FidelityPlanPlanner(0, 1, promotion_count=1) if planner is None else planner
    )
    chosen = problem if hard_max_fe is None else problem.derive(hard_max_fe=hard_max_fe)
    return Optimizer(
        chosen,
        strategy=DirectStrategy(
            n_offspring,
            algorithm=baseline_ga(problem),
            evaluation_planner=planner,
        ),
        initializer=FixedRows(SAMPLE_GENOMES.tolist()),
        termination=max_gen(generations),
    )


def direct_promotion_runtime(
    problem,
    evaluator,
    *,
    n_offspring: int = 2,
    generations: int = 1,
    planner=None,
    hard_max_fe: int | None = None,
    on_failure: str | None = None,
):
    planner = (
        FidelityPlanPlanner(0, 1, promotion_count=1) if planner is None else planner
    )
    strategy = DirectStrategy(
        n_offspring,
        algorithm=baseline_ga(problem),
        evaluation_planner=planner,
    )
    options: dict[str, object] = {
        "initializer": FixedRows(SAMPLE_GENOMES.tolist()),
        "termination": max_gen(generations),
        "seed": 5,
    }
    if hard_max_fe is not None:
        options["hard_max_fe"] = hard_max_fe
    if on_failure is not None:
        options["on_failure"] = on_failure
    return strategy_runtime_context(problem, strategy, evaluator, **options)

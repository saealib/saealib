"""The observation reports each optimization subtree's surrogate accuracy."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from test_branch_solve import _drive as _branch_drive
from test_branch_solve import _run as _branch_run
from test_driver import ScriptedEvaluator, Strategy

from saealib import (
    GA,
    CrossoverBLXAlpha,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    KNNObjectiveSet,
    LHSInitializer,
    LocalSurrogateManager,
    MeanPrediction,
    MixedFeedback,
    MutationUniform,
    Optimizer,
    Problem,
    RatioEvaluation,
    RBFSurrogate,
    SequentialSelection,
    SerialEvaluator,
    TruncationSelection,
    max_gen,
)
from saealib.component import Component
from saealib.execution.bindings import _fill_defaults
from saealib.execution.conversion import _convert_components
from saealib.execution.driving import Optimizer as DrivingOptimizer
from saealib.execution.islands import Islands
from saealib.surrogate import ArchiveObjectiveSet
from saealib.surrogate.accuracy import AccuracyEvaluator, SurrogateAccuracy
from saealib.surrogate.rbf_kernels import GaussianKernel


class _KnownAccuracy(AccuracyEvaluator):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def evaluate(self, surrogate: Any, train_x: Any, train_y: Any) -> SurrogateAccuracy:
        del surrogate, train_y
        return SurrogateAccuracy(
            metrics={"spearman": float(self.value)}, n_samples=len(train_x)
        )


class _Reported(Component):
    reports_surrogate_accuracy = True
    last_accuracy = SurrogateAccuracy(metrics={"spearman": 0.7}, n_samples=3)


class _Unreported(Component):
    last_accuracy = SurrogateAccuracy(metrics={"spearman": 0.2}, n_samples=1)


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-4.0, -4.0],
        ub=[4.0, 4.0],
        constraints=[],
    )


def _ga() -> GA:
    return GA(
        crossover=CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        mutation=MutationUniform(prob_var=0.1),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _ib_strategy(manager: Any) -> IndividualBasedStrategy:
    return IndividualBasedStrategy(
        0.5,
        surrogate_manager=manager,
        algorithm=_ga(),
        acquisition=MeanPrediction(),
        evaluation_planner=RatioEvaluation(0.5, sanitize_nonfinite=True),
        feedback_builder=MixedFeedback(),
    )


def _ib_optimizer(manager: Any) -> Optimizer:
    return Optimizer(
        _problem(),
        strategy=_ib_strategy(manager),
        initializer=LHSInitializer(4, 2),
        termination=max_gen(2),
    )


def test_a_default_ib_run_reports_its_manager_key_as_read_only() -> None:
    runtime = Optimizer(_problem(), termination=max_gen(2)).create_runtime(seed=1)
    try:
        states = list(runtime.iterate())
    finally:
        runtime.close()

    assert states
    mapping = states[-1].surrogate_accuracy
    assert set(mapping) == {"strategy.surrogate_manager"}
    assert mapping["strategy.surrogate_manager"] is None
    with pytest.raises(TypeError):
        mapping["strategy.surrogate_manager"] = None


def test_reported_accuracies_are_keyed_by_position_and_detached_from_later_fits() -> (
    None
):
    manager = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        ArchiveObjectiveSet(),
        accuracy_evaluator=_KnownAccuracy(0.8),
    )
    runtime = _ib_optimizer(manager).create_runtime(seed=1)
    try:
        states = list(runtime.iterate())
        final = states[-1]
        component = cast(Any, runtime.optimizer.strategy).surrogate_manager
        accuracy = component.last_accuracy
        assert accuracy is not None
        accuracy.metrics["spearman"] = 0.1
    finally:
        runtime.close()

    assert states[0].surrogate_accuracy["strategy.surrogate_manager"] is None
    reported = final.surrogate_accuracy["strategy.surrogate_manager"]
    assert reported is not None
    assert reported.metrics["spearman"] == pytest.approx(0.8)


def test_only_declared_components_report_an_accuracy() -> None:
    strategy = Strategy(n=2)
    strategy.reported = _Reported()
    strategy.unreported = _Unreported()
    optimizer = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=None,
        termination=max_gen(1),
    )
    runtime = optimizer.create_runtime(seed=1)
    try:
        final = runtime.run()
    finally:
        runtime.close()

    mapping = final.surrogate_accuracy
    assert set(mapping) == {"strategy.reported"}
    assert mapping["strategy.reported"] is not None
    assert mapping["strategy.reported"].metrics["spearman"] == pytest.approx(0.7)


def test_an_island_observation_reports_its_own_subtree_accuracy() -> None:
    def island() -> Optimizer:
        return DrivingOptimizer(
            strategy=Strategy(n=2),
            initializer=None,
            termination=max_gen(1),
        )

    root = Islands([island(), island()], migration_interval=0)
    root.islands[0].strategy.surrogate_manager = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
    )._for_driver()
    runtime = _runtime_configured(root, _problem(), ScriptedEvaluator(), seed=1)
    try:
        runtime.run()
        mappings = [dict(item.observation.surrogate_accuracy) for item in root.islands]
        root_mapping = dict(runtime.optimization.observation.surrogate_accuracy)
    finally:
        runtime.close()

    assert set(mappings[0]) == {"islands[0].strategy.surrogate_manager"}
    assert mappings[0]["islands[0].strategy.surrogate_manager"] is None
    assert mappings[1] == {}
    assert root_mapping == {}


def test_a_local_manager_reports_its_accuracy_at_its_position() -> None:
    manager = LocalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        KNNObjectiveSet(3),
        accuracy_evaluator=_KnownAccuracy(0.6),
    )
    runtime = _ib_optimizer(manager).create_runtime(seed=1)
    try:
        final = runtime.run()
    finally:
        runtime.close()

    reported = final.surrogate_accuracy["strategy.surrogate_manager"]
    assert reported is not None
    assert "spearman" in reported.metrics


def test_a_branch_and_solve_copy_report_its_own_subtree_accuracy() -> None:
    manager = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        ArchiveObjectiveSet(),
        accuracy_evaluator=_KnownAccuracy(0.8),
    )
    inner = DrivingOptimizer(
        strategy=_ib_strategy(manager),
        initializer=LHSInitializer(4, 2),
        termination=max_gen(2),
    )
    _fill_defaults(inner, _problem())
    inner = _convert_components(inner, problem=_problem())
    solve_states: list[Any] = []
    branch_states: list[Any] = []
    detached: list[bool] = []

    def action(strategy: Any, progress: Any) -> None:
        if progress.step != 1:
            return
        problem = _problem()
        solve_states.append(
            strategy.solve(
                strategy.inner,
                key="solve",
                problem=problem,
                evaluator=SerialEvaluator(),
            )
        )
        copied = strategy.branch(
            strategy.inner,
            key="branch",
            problem=problem,
            evaluator=SerialEvaluator(),
        )
        while copied.step_once().value != "finished":
            pass
        observation = copied.observation
        branch_states.append(observation)
        component = copied.strategy.surrogate_manager
        if (
            observation.surrogate_accuracy.get(
                f"{observation.position}.strategy.surrogate_manager"
            )
            is not None
        ):
            detached.append(
                observation.surrogate_accuracy[
                    f"{observation.position}.strategy.surrogate_manager"
                ]
                is not component.last_accuracy
            )
            component.last_accuracy.metrics["spearman"] = 0.1

    runtime, _, _, _ = _branch_run(
        action, _problem(), attrs={"inner": inner}, generations=2
    )
    try:
        statuses = _branch_drive(runtime)
        assert statuses[-1].value == "finished"
    finally:
        runtime.close()

    assert solve_states
    solve_mapping = solve_states[0].surrogate_accuracy
    solve_key = f"{solve_states[0].position}.strategy.surrogate_manager"
    assert set(solve_mapping) == {solve_key}
    assert solve_mapping[solve_key] is not None
    assert solve_mapping[solve_key].metrics["spearman"] == pytest.approx(0.8)

    assert branch_states
    branch_mapping = branch_states[0].surrogate_accuracy
    branch_key = f"{branch_states[0].position}.strategy.surrogate_manager"
    assert set(branch_mapping) == {branch_key}
    assert branch_mapping[branch_key] is not None
    assert branch_mapping[branch_key].metrics["spearman"] == pytest.approx(0.8)
    assert all(detached)

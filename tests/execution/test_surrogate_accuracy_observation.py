"""The observation reports each optimization subtree's surrogate accuracy."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import run_branch_template as _branch_run
from _support.runtime_control import drive_to_finish as _branch_drive
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy
from _support.surrogate_fixtures import FixedAccuracyEvaluator

from saealib import (
    Optimizer,
    Problem,
    max_gen,
)
from saealib.acquisition import MeanPrediction
from saealib.algorithm import GA
from saealib.component import Component
from saealib.crossover import BLXAlpha
from saealib.evaluation_planner import Ratio
from saealib.evaluator import Serial
from saealib.execution._composition_defaults import _fill_defaults
from saealib.execution.islands import Islands
from saealib.execution.optimizer import Optimizer as DrivingOptimizer
from saealib.feedback import Mixed
from saealib.initializer import LHS
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import IndividualBased
from saealib.surrogate import RBF
from saealib.surrogate.accuracy_evaluator import SurrogateAccuracy
from saealib.surrogate.manager import (
    Global,
    Local,
)
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.training_set import ArchiveObjective, KNNObjective
from saealib.survivor_selection import Truncation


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
        crossover=BLXAlpha(prob=0.9, alpha=0.4),
        mutation=Uniform(prob_var=0.1),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )


def _ib_strategy(manager: Any) -> IndividualBased:
    return IndividualBased(
        0.5,
        surrogate_manager=manager,
        algorithm=_ga(),
        acquisition=MeanPrediction(),
        evaluation_planner=Ratio(0.5, sanitize_nonfinite=True),
        feedback=Mixed(),
    )


def _ib_optimizer(manager: Any) -> Optimizer:
    return Optimizer(
        _problem(),
        strategy=_ib_strategy(manager),
        initializer=LHS(4, 2),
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
    manager = Global(
        RBF(Gaussian()),
        ArchiveObjective(),
        accuracy_evaluator=FixedAccuracyEvaluator(0.8),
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
    strategy = ScriptedStrategy(n=2)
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
            strategy=ScriptedStrategy(n=2),
            initializer=None,
            termination=max_gen(1),
        )

    root = Islands([island(), island()], migration_interval=0)
    root.islands[0].strategy.surrogate_manager = Global(
        RBF(Gaussian()), ArchiveObjective()
    )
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
    manager = Local(
        RBF(Gaussian()),
        KNNObjective(3),
        accuracy_evaluator=FixedAccuracyEvaluator(0.6),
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
    manager = Global(
        RBF(Gaussian()),
        ArchiveObjective(),
        accuracy_evaluator=FixedAccuracyEvaluator(0.8),
    )
    inner = DrivingOptimizer(
        strategy=_ib_strategy(manager),
        initializer=LHS(4, 2),
        termination=max_gen(2),
    )
    _fill_defaults(inner, _problem())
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
                evaluator=Serial(),
            )
        )
        copied = strategy.branch(
            strategy.inner,
            key="branch",
            problem=problem,
            evaluator=Serial(),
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

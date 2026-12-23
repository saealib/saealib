"""Termination conditions inside the driven runtime.

A condition is a component at its own position, a threshold written at the
commit point applies from the next observation the run consults, and the
stagnation history is written inside the condition's own role.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.driven_runtimes import scripted_optimizer_root, scripted_runtime
from _support.problems import constant_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy

from saealib.component.config import capture_configuration
from saealib.exceptions import ConfigurationError
from saealib.execution.commit import SetParameter
from saealib.execution.driving import StepStatus
from saealib.problem import Problem
from saealib.problem.constraint import InequalityConstraint
from saealib.registry import to_spec
from saealib.termination import (
    Termination,
    _MaxFe,
    _OrCondition,
    _Stalled,
    f_target,
    max_fe,
    max_gen,
    max_steps,
    stalled,
)


def _infeasible_problem() -> Problem:
    return Problem(
        func=lambda x: 0.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: 1.0)],
    )


def _drive_until_finished(runtime):
    statuses = []
    for _ in range(20):
        statuses.append(runtime.step())
        if statuses[-1] is StepStatus.FINISHED:
            return statuses
    raise AssertionError("the run did not finish")


def test_f_target_does_not_stop_on_an_infeasible_row() -> None:
    condition = Termination(f_target(0.5), max_steps(2))
    runtime = _runtime_configured(
        scripted_optimizer_root(ScriptedStrategy(n=2), condition),
        _infeasible_problem(),
        ScriptedEvaluator(),
        seed=11,
    )
    try:
        _drive_until_finished(runtime)
        assert runtime.optimization.observation.step == 2
        assert runtime.optimization.finish_reason == "termination"
        archive = runtime.optimization.observation.archive
        assert (np.asarray(archive.get_array("cv")) > 0.0).all()
    finally:
        runtime.close()


def test_stalled_does_not_stop_before_the_first_feasible_row() -> None:
    stall = stalled(2)
    assert isinstance(stall, _Stalled)
    condition = Termination(stall, max_steps(4))
    runtime = _runtime_configured(
        scripted_optimizer_root(ScriptedStrategy(n=2), condition),
        _infeasible_problem(),
        ScriptedEvaluator(),
        seed=11,
    )
    try:
        _drive_until_finished(runtime)
        assert runtime.optimization.observation.step == 4
        assert runtime.optimization.finish_reason == "termination"
        assert stall._best is None
        assert stall._stall_gen is None
    finally:
        runtime.close()


def test_a_combination_sits_at_the_condition_positions() -> None:
    condition = max_fe(2) | stalled(10)
    assert isinstance(condition, _OrCondition)
    assert isinstance(condition.left, _MaxFe)
    assert isinstance(condition.right, _Stalled)
    runtime = scripted_runtime(
        ScriptedStrategy(n=2), termination=Termination(condition)
    )
    events: list[tuple[str, str, bool]] = []

    def record(event) -> None:
        if event.phase == "before":
            events.append(
                (
                    str(event.position),
                    event.method,
                    event.inputs["state"] is runtime.optimization.observation,
                )
            )

    runtime.hooks.subscribe(record, role="termination")
    try:
        assert str(runtime.tree.position_of(condition)) == "termination.conditions[0]"
        assert (
            str(runtime.tree.position_of(condition.left))
            == "termination.conditions[0].left"
        )
        assert (
            str(runtime.tree.position_of(condition.right))
            == "termination.conditions[0].right"
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert events == [
            ("termination", "is_terminated", True),
            ("termination.conditions[0]", "is_terminated", True),
            ("termination.conditions[0].left", "is_terminated", True),
        ]
    finally:
        runtime.close()


def test_a_termination_saved_with_its_composed_condition_runs_in_the_driver() -> None:
    termination = Termination(max_gen(2))
    termination.__dict__["_condition"] = termination.conditions[0]
    runtime = scripted_runtime(
        ScriptedStrategy(n=2), termination=pickle.loads(pickle.dumps(termination))
    )
    try:
        assert [runtime.step() for _ in range(4)] == [
            StepStatus.ADVANCED,
            StepStatus.ADVANCED,
            StepStatus.ADVANCED,
            StepStatus.FINISHED,
        ]
        assert runtime.optimization.observation.fe == 6
        assert runtime.optimization.observation.gen == 2
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_setting_a_value_threshold_at_the_commit_point_changes_the_next_decision() -> (
    None
):
    condition = max_fe(6) | stalled(10)
    assert isinstance(condition, _OrCondition)
    assert isinstance(condition.left, _MaxFe)
    runtime = scripted_runtime(
        ScriptedStrategy(n=2), termination=Termination(condition)
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(SetParameter("termination.conditions[0].left", "value", 2))
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert condition.left.value == 2
    finally:
        runtime.close()


def test_setting_the_stalled_window_after_the_history_keeps_it() -> None:
    stall = stalled(10)
    assert isinstance(stall, _Stalled)
    runtime = _runtime_configured(
        scripted_optimizer_root(ScriptedStrategy(n=2), Termination(max_gen(2) & stall)),
        constant_problem(),
        ScriptedEvaluator(),
        seed=11,
    )
    try:
        for _ in range(6):
            assert runtime.step() is StepStatus.ADVANCED
        assert (stall._best, stall._stall_gen) == (0.0, 2)
        runtime.request(SetParameter("termination.conditions[0].right", "window", 4))
        runtime.request(SetParameter("termination.conditions[0].right", "tol", 0.5))
        assert runtime.step() is StepStatus.ADVANCED
        assert (stall._best, stall._stall_gen) == (0.0, 2)
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.optimization.observation.gen == 6
        assert (stall.window, stall.tol) == (4, 0.5)
        assert to_spec(stall) == {
            "type": "stalled",
            "params": {"window": 4, "tol": 0.5},
        }
        captured = {
            str(entry.position): dict(entry.parameters)
            for entry in capture_configuration(runtime.tree).entries
        }
        assert captured["termination.conditions[0].right"] == {
            "window": 4,
            "tol": 0.5,
        }
    finally:
        runtime.close()


def test_the_stagnation_history_is_written_inside_the_condition_role() -> None:
    runtime = _runtime_configured(
        scripted_optimizer_root(ScriptedStrategy(n=2), Termination(stalled(0))),
        constant_problem(),
        ScriptedEvaluator(),
        seed=11,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_refused_write_leaves_the_threshold_and_the_history_unchanged() -> None:
    stall = stalled(2)
    assert isinstance(stall, _Stalled)
    runtime = _runtime_configured(
        scripted_optimizer_root(ScriptedStrategy(n=2), Termination(stall)),
        constant_problem(),
        ScriptedEvaluator(),
        seed=11,
    )
    try:
        assert str(runtime.tree.position_of(stall)) == "termination.conditions[0]"
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert (stall._best, stall._stall_gen) == (0.0, 0)
        with pytest.raises(ConfigurationError) as refused:
            runtime.request(SetParameter("termination.conditions[0]", "_best", 5.0))
        assert refused.value.code == "parameter_not_settable"
        assert (stall.window, stall.tol) == (2, 1e-8)
        assert (stall._best, stall._stall_gen) == (0.0, 0)
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.observation.gen == 2
    finally:
        runtime.close()


def test_a_negative_tolerance_after_the_history_advances_the_stall_generation() -> None:
    stall = stalled(2)
    assert isinstance(stall, _Stalled)
    runtime = _runtime_configured(
        scripted_optimizer_root(ScriptedStrategy(n=2), Termination(stall)),
        constant_problem(),
        ScriptedEvaluator(),
        seed=11,
    )
    try:
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
        assert (stall._best, stall._stall_gen) == (0.0, 0)
        runtime.request(SetParameter("termination.conditions[0]", "tol", -1.0))
        assert runtime.step() is StepStatus.ADVANCED
        assert (stall._best, stall._stall_gen) == (0.0, 2)
        assert stall.tol == -1.0
        assert to_spec(stall)["params"]["tol"] == -1.0
        assert runtime.step() is StepStatus.ADVANCED
        assert (stall._best, stall._stall_gen) == (0.0, 3)
    finally:
        runtime.close()


def test_a_shared_operand_is_refused_in_the_tree() -> None:
    builders = (
        lambda condition: Termination(condition, condition),
        lambda condition: Termination(condition | condition),
    )
    for build in builders:
        with pytest.raises(ConfigurationError) as refused:
            scripted_runtime(ScriptedStrategy(n=2), termination=build(stalled(0)))
        assert refused.value.code == "duplicate_component_placement"
